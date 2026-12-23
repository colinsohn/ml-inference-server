FROM ubuntu:24.04 AS builder
RUN apt-get update && apt-get install -y --no-install-recommends g++ make \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /build
COPY Makefile ./
COPY include/ include/
COPY src/ src/
RUN make build/ml-infer-cli

FROM ubuntu:24.04 AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends libstdc++6 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=builder /build/build/ml-infer-cli /usr/local/bin/ml-infer-cli
USER 10001:10001
WORKDIR /tmp
ENTRYPOINT ["/usr/local/bin/ml-infer-cli"]
CMD ["serve", "/models/model.bin", "fraud_scorer", "8080", "4", "64"]
