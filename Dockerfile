ARG BASE_IMAGE=pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime
FROM ${BASE_IMAGE}
ARG INSTALL_GDCP=1
RUN apt-get update && apt-get install -y --no-install-recommends git util-linux \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/iobench
COPY . .
# Pin the installed CUDA build while resolving the remaining dependencies.
RUN python -c 'from importlib.metadata import version; print("torch==" + version("torch"))' > /tmp/base-torch.txt \
    && case "$INSTALL_GDCP" in 1) package='.[gdcp]' ;; 0) package='.' ;; *) exit 2 ;; esac \
    && python -m pip install --no-cache-dir -c /tmp/base-torch.txt "$package" \
    && rm /tmp/base-torch.txt
ENTRYPOINT ["asb-ckpt"]
CMD ["--help"]
