FROM python:3.12-slim

WORKDIR /app

COPY requirements-web.txt .
RUN pip install --no-cache-dir -r requirements-web.txt

COPY drone_fleet_coordinator/ ./drone_fleet_coordinator/
COPY data/ ./data/
COPY static/ ./static/
COPY webapp.py .

ENV MPLCONFIGDIR=/tmp/matplotlib
EXPOSE 8080
CMD ["gunicorn", "--bind", "0.0.0.0:8080", "--workers", "1", "--threads", "4", "--timeout", "120", "--preload", "webapp:app"]
