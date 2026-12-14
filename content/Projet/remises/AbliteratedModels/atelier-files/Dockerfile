# Environnement reproductible pour l'atelier Heretic (abliteration).
# Image de base : PyTorch + CUDA 12.8 (compatible RTX 20xx à 50xx).
FROM pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime

# Le dépôt Heretic a été archivé le 2026-11-28 : on fixe le dernier commit.
ARG HERETIC_COMMIT=cd315cbceb0232755a1e4402ac42a5ffb10398e1

RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

RUN git clone https://github.com/p-e-w/heretic.git /opt/heretic \
    && cd /opt/heretic \
    && git checkout ${HERETIC_COMMIT} \
    && pip install --no-cache-dir -e .

# Les modèles téléchargés vont dans /root/.cache/huggingface (à monter en volume).
ENV HF_HOME=/root/.cache/huggingface
WORKDIR /work

ENTRYPOINT ["heretic"]
CMD ["--help"]
