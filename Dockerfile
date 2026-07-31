FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/
COPY model/ ./model/

EXPOSE 5000

# Use a production WSGI server rather than Flask's dev server
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--chdir", "app", "app:app"]
