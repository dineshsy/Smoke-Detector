# Alternative simple Dockerfile
FROM python:3.9

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Set work directory
WORKDIR /app

# Install system dependencies for OpenCV
RUN apt-get update && apt-get install -y \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libgomp1 \
    ffmpeg \
    libfontconfig1 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python packages
COPY requirements.txt .

# Install core packages first
RUN pip install --no-cache-dir \
    Django==4.2 \
    opencv-python-headless \
    torch \
    torchvision \
    ultralytics \
    Pillow \
    numpy \
    matplotlib \
    pandas \
    seaborn \
    scipy \
    PyYAML \
    requests \
    tqdm

# Copy project files
COPY . .

# Create necessary directories
RUN mkdir -p media/samples media/uploads staticfiles

# Run migrations and collect static files
RUN python manage.py migrate
RUN python manage.py collectstatic --noinput

# Expose port
EXPOSE 8000

# Run the application
CMD ["python", "manage.py", "runserver", "0.0.0.0:8000"]
