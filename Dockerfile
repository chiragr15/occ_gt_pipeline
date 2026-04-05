FROM python:3.12-slim

# Minimal system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# Install python deps
COPY requirements.txt /workspace/requirements.txt
RUN pip install --no-cache-dir -U pip && \
    pip install --no-cache-dir -r /workspace/requirements.txt

# Copy only what's needed
COPY pyproject.toml /workspace/pyproject.toml
COPY src /workspace/src

# Editable install
RUN pip install --no-cache-dir -e .

# Default show help
CMD ["python", "-m", "occ.cli.generate_gt", "--help"]