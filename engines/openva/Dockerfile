# The openVA engine behind P1 (InterVA-5) and P2 (InSilicoVA). See docs/openva-engine.md.
#
# Based on the Docker setup Nilesh Joshi wrote in github.com/nileshvj2/openVA, recreated in this
# repository under its MIT licence. openVA, InterVA5 and InSilicoVA are GPL-licensed: they are
# installed into the image from the R package repository and never copied into this repository.
#
# Two pins make a rebuild reproducible: the base image by digest, and the package snapshot date.
# Without them, two builds weeks apart install different package versions, and a run's numbers
# could move for a reason no record would show. Every run still records what it actually loaded,
# in its engine.json.
#
# Build with `va openva build`, which also sets VA_SCRIPT_SHA256 so a run can refuse an image
# built from an older run_openva.R.

FROM rocker/r-ver:4.5.1@sha256:03b023fbf7b1b24ac1bb8b2ac5fd7e15a767e67b40ff50c155e328110981c2aa

ARG DEBIAN_FRONTEND=noninteractive
ARG VA_SCRIPT_SHA256=unset

ENV JAVA_HOME=/usr/lib/jvm/default-java

# A JDK for rJava (InSilicoVA's sampler runs in Java), compilers for packages without a binary
# build, and the libraries ggplot2's dependencies link against.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        gfortran \
        default-jdk-headless \
        libcurl4-openssl-dev \
        libssl-dev \
        libxml2-dev \
        libfontconfig1-dev \
        libfreetype6-dev \
        libpng-dev \
        libjpeg-dev \
        libtiff-dev \
    && R CMD javareconf \
    && rm -rf /var/lib/apt/lists/*

# Dated snapshot of the package repository, read by the base image's Rprofile.site: the same date
# gives the same package versions. This is the date the pinned base image itself carries, restated
# here so that the pin is visible and survives a change of base image. To move forward, change the
# date and rebuild; the run then refuses older images, because the Dockerfile is in the script hash.
ENV CRAN=https://p3m.dev/cran/__linux__/noble/2025-10-30

# rJava first, so a Java problem fails here with a clear message. InSilicoVA is installed by
# name: dependency discovery has been seen to skip it.
RUN Rscript -e "install.packages('rJava'); stopifnot(requireNamespace('rJava', quietly = TRUE))" \
    && Rscript -e "install.packages(c('jsonlite', 'InterVA5', 'InSilicoVA', 'openVA'))" \
    && Rscript -e "for (p in c('jsonlite', 'rJava', 'InterVA5', 'InSilicoVA', 'openVA')) \
        if (!requireNamespace(p, quietly = TRUE)) stop('package not installed: ', p)"

RUN useradd --create-home --uid 1000 --shell /bin/bash openva \
    && mkdir -p /opt/va-openva /work \
    && chown openva:openva /work

COPY run_openva.R export_sample.R /opt/va-openva/

LABEL org.va.openva.script-sha256="${VA_SCRIPT_SHA256}"

USER openva
WORKDIR /work

ENTRYPOINT ["Rscript"]
