"""Dependency-free client for the loopback C++17 inference endpoint; no retries."""
import json
import math
import re
import urllib.error
import urllib.parse
import urllib.request


class InferenceError(RuntimeError):
    def __init__(self, category, status=None):
        super().__init__(category)
        self.category, self.status = category, status


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class InferenceClient:
    def __init__(self, base_url, model, output_dim, timeout_seconds=2.0):
        url = urllib.parse.urlsplit(base_url)
        if (url.scheme != 'http' or url.hostname not in ('127.0.0.1', 'localhost', '::1')
                or url.username or url.password or url.query or url.fragment or url.path not in ('', '/')):
            raise ValueError('base URL must be plain loopback HTTP without credentials/path')
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,128}', model):
            raise ValueError('invalid model name')
        if type(output_dim) is not int or not 1 <= output_dim <= 10000:
            raise ValueError('invalid output dimension')
        if not math.isfinite(timeout_seconds) or not 0 < timeout_seconds <= 60:
            raise ValueError('invalid transport timeout')
        self.url = base_url.rstrip('/') + '/v1/models/' + model + ':predict'
        self.model, self.output_dim, self.timeout = model, output_dim, timeout_seconds

    def predict(self, features, timeout_ms=200):
        values = list(features)
        if (not values or any(type(x) not in (int, float) or not math.isfinite(x) for x in values)
                or type(timeout_ms) is not int or not 1 <= timeout_ms <= 60000):
            raise ValueError('features must be finite numbers and timeout_ms in [1,60000]')
        payload = json.dumps({'features': values, 'timeout_ms': timeout_ms}, allow_nan=False).encode()
        if len(payload) > 65536:
            raise ValueError('request exceeds server body cap')
        request = urllib.request.Request(self.url, data=payload, headers={'Content-Type': 'application/json'})
        # Each request has independent transport state. Ignore proxy environment;
        # redirect responses remain errors instead of moving inference data elsewhere.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
        try:
            with opener.open(request, timeout=self.timeout) as response:
                body = response.read(65537)
        except urllib.error.HTTPError as error:
            status = error.code
            error.close()
            raise InferenceError('http_error', status) from None
        except (OSError, urllib.error.URLError, TimeoutError):
            raise InferenceError('transport_error') from None
        try:
            if len(body) > 65536:
                raise ValueError('oversized response')
            parsed = json.loads(body)
            probabilities = parsed['probabilities']
            if (parsed['model'] != self.model or not isinstance(probabilities, list)
                    or len(probabilities) != self.output_dim
                    or any(type(x) not in (int, float) or not math.isfinite(x) or not 0 <= x <= 1
                           for x in probabilities)
                    or abs(sum(probabilities) - 1) > 1e-5):
                raise ValueError('invalid probabilities')
        except (ValueError, KeyError, TypeError, UnicodeError):
            raise InferenceError('invalid_response') from None
        return probabilities
