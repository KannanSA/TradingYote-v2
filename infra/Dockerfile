# syntax=docker/dockerfile:1
FROM debian:bookworm-slim AS cpp
ARG TARGETARCH
RUN apt-get update && apt-get install -y --no-install-recommends \
    g++ ninja-build cmake libboost-dev libssl-dev libcurl4-openssl-dev curl ca-certificates && rm -rf /var/lib/apt/lists/*
RUN case "$TARGETARCH" in \
    amd64) arch=x64; hash=8344d55f93d5bc5021ce342db50f62079daf39aaafb5d311a451846228be49b3 ;; \
    arm64) arch=aarch64; hash=bb76395092d150b52c7092dc6b8f2fe4d80f0f3bf0416d2f269193e347e24702 ;; \
    *) exit 1 ;; esac && \
    curl -fsSL --retry 3 https://github.com/microsoft/onnxruntime/releases/download/v1.22.0/onnxruntime-linux-$arch-1.22.0.tgz -o /tmp/ort.tgz && \
    echo "$hash  /tmp/ort.tgz" | sha256sum -c - && mkdir /ort && tar xzf /tmp/ort.tgz -C /ort --strip-components=1
WORKDIR /app
COPY engine engine
COPY ml/alpha.onnx ml/hybrid.onnx ml/agreement.onnx ml/
RUN cmake -S engine -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DNATIVE=OFF -DORT_ROOT=/ort && \
    cmake --build build --parallel 3 && ctest --test-dir build --output-on-failure

FROM debian:bookworm-slim AS engine
RUN apt-get update && apt-get install -y --no-install-recommends libcurl4 libssl3 ca-certificates libstdc++6 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY --from=cpp /ort/lib/libonnxruntime.so* /usr/local/lib/
COPY --from=cpp /app/build/engine /app/build/backtest /app/build/generate ./
COPY ml/alpha.onnx ml/hybrid.onnx ml/agreement.onnx ml/
ENV LD_LIBRARY_PATH=/usr/local/lib
USER 65532:65532
ENTRYPOINT ["/app/engine"]
CMD ["--mode","synthetic"]

FROM node:24-bookworm-slim AS frontend
WORKDIR /app
COPY dashboard/package*.json ./
RUN npm ci
COPY dashboard/ ./
ENV NEXT_TELEMETRY_DISABLED=1
RUN npm run build

FROM node:24-bookworm-slim AS dashboard
WORKDIR /app
COPY --from=frontend /app/out out
COPY --from=frontend /app/node_modules/ws node_modules/ws
COPY --from=cpp /ort/lib/libonnxruntime.so* /usr/local/lib/
COPY --from=cpp /app/build/backtest /app/backtest
COPY ml/alpha.onnx ml/hybrid.onnx ml/agreement.onnx ml/
COPY dashboard/gateway.mjs dashboard/lab.mjs ./
ENV LD_LIBRARY_PATH=/usr/local/lib HOST=0.0.0.0 PORT=8080 BACKTEST=/app/backtest MODEL=/app/ml/alpha.onnx
EXPOSE 8080
USER node
CMD ["node","gateway.mjs"]
