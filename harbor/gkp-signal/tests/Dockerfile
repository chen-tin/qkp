FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends yosys nextpnr-ice40 fpga-icestorm fpga-icestorm-chipdb iverilog && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir numpy==2.2.6 scipy==1.15.3 qutip==5.3.1 matplotlib==3.10.3 threadpoolctl==3.6.0
ADD https://codeload.github.com/chen-tin/qkp/tar.gz/4903f9c1ec8447a4cfc8072f4faa39539927464d /tmp/qkp.tar.gz
RUN mkdir /opt/qkp && tar xzf /tmp/qkp.tar.gz --strip-components=1 -C /opt/qkp && rm /tmp/qkp.tar.gz
ENV PYTHONPATH=/opt/qkp OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
COPY . /tests/
