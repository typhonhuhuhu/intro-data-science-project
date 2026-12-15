FROM mcr.microsoft.com/devcontainers/python:1-3.12-bookworm

# This image carries an unused Yarn APT feed whose old signing key can break
# subsequent Feature installations. The app builds with npm inside its own
# Node image, so remove this unrelated feed and retain normal APT verification.
RUN rm -f /etc/apt/sources.list.d/yarn.list /etc/apt/sources.list.d/yarn.sources

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 tzdata curl \
    && rm -rf /var/lib/apt/lists/*
