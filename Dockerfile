# 镜像只装依赖，代码通过 docker-compose 的卷挂载进容器（改代码不用重新构建镜像）
FROM python:3.11-slim

# LightGBM 的 Linux 版依赖 libgomp；pymysql 连 MySQL 8 需要 cryptography（已在 requirements）
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
# 国内镜像源加速；在海外网络可删除 -i 参数
RUN pip install --no-cache-dir -r requirements.txt \
      -i https://pypi.tuna.tsinghua.edu.cn/simple

ENV PYTHONUNBUFFERED=1 \
    PMC_DB_URL=mysql+pymysql://root:pmc@db:3306/pmc?charset=utf8mb4 \
    PMC_WEB_HOST=0.0.0.0

CMD ["python", "src/web/app.py"]
