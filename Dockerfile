FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 DEFECTVISION_THREADS=4
WORKDIR /app
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY defectvision ./defectvision
COPY artifacts/model.npz ./artifacts/model.npz
EXPOSE 8000
CMD ["python", "-m", "defectvision", "serve", "--host", "0.0.0.0"]

