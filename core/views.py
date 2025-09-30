import os
import base64
import json
from django.shortcuts import render, redirect 
from django.views.decorators.csrf import csrf_exempt
from django.http import JsonResponse, HttpResponse
from core.models import Alert, FileUpload
from django.conf import settings
from django.http import StreamingHttpResponse
from core.camera import VideoCamera, LiveCamera
from time import time, sleep
import torch
import cv2
import numpy as np

def index(request):

    if request.method == 'POST':
        
        name = request.POST.get('name')
        file = request.FILES.get('file')

        fileUpload = FileUpload.objects.create(name=name,
                                               file=file)
        fileUpload.save()
        return redirect('index')
    
    data = FileUpload.objects.all()
    context = {"data":data} 
    
    return render(request, 'index.html', context)

def deleteSample(request, pk):
    file = FileUpload.objects.get(id=pk)
    file_name = file.file.name
    file_path = os.path.join(settings.MEDIA_ROOT, file_name)
    os.remove(file_path)
    file.delete()
    return redirect('index')

def alertsList(request):
    alerts = Alert.objects.all()
    context = {"alerts":alerts}
    return render(request, 'alerts.html', context)

def videoFrame(camera):

    prev_frame_time = 0
    new_frame_time = 0
    prev_counts = {}

    while True:
        
        try:
            image = camera.get_frame()
        except TypeError:
            return redirect('index')
        
        new_frame_time = time()
        try:
            fps = int(1 / (new_frame_time - prev_frame_time))
        except ZeroDivisionError:
            fps = 0
        
        res_img = cv2.putText(image, f'FPS: {fps}', (50,100), cv2.FONT_HERSHEY_SIMPLEX, 
                   1, (0,255,0), 2, cv2.LINE_AA)
        _, jpeg = cv2.imencode('.jpg', res_img)
        frame = jpeg.tobytes()
        prev_frame_time = new_frame_time

        if not frame:
            continue
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n\r\n')

def stream(request, pk):
    file = FileUpload.objects.get(id=pk)
    file_name = file.file.name
    file_path = os.path.join(settings.MEDIA_ROOT, file_name)
    camera = VideoCamera(src=file_path)
    yields = videoFrame(camera)
    return StreamingHttpResponse(yields,
                                 content_type='multipart/x-mixed-replace; boundary=frame')

def show(request):
    return render(request, 'sample.html')

# Global variable to store the live camera instance
live_camera = None

def live_stream(request):
    """View for live camera streaming page"""
    return render(request, 'live_stream.html')

@csrf_exempt
def process_frame(request):
    """Endpoint to receive frames from browser camera"""
    global live_camera
    
    if request.method == 'POST':
        try:
            data = json.loads(request.body)
            frame_data = data.get('frame')
            
            if frame_data:
                # Remove the data:image/jpeg;base64, prefix
                frame_data = frame_data.split(',')[1]
                
                # Decode base64 image
                img_data = base64.b64decode(frame_data)
                nparr = np.frombuffer(img_data, np.uint8)
                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                
                if frame is None:
                    return JsonResponse({'success': False, 'error': 'Failed to decode frame'})
                
                # Initialize live camera if not exists
                if live_camera is None:
                    try:
                        live_camera = LiveCamera()
                    except Exception as e:
                        print(f"Error initializing LiveCamera: {e}")
                        return JsonResponse({'success': False, 'error': f'Failed to initialize camera: {str(e)}'})
                
                # Process the frame
                result_frame = live_camera.process_frame(frame)
                
                # Encode result back to base64
                _, buffer = cv2.imencode('.jpg', result_frame)
                encoded_img = base64.b64encode(buffer).decode('utf-8')
                
                return JsonResponse({
                    'success': True,
                    'processed_frame': f'data:image/jpeg;base64,{encoded_img}'
                })
            else:
                return JsonResponse({'success': False, 'error': 'No frame data received'})
            
        except json.JSONDecodeError:
            return JsonResponse({'success': False, 'error': 'Invalid JSON data'})
        except Exception as e:
            print(f"Error in process_frame: {e}")
            return JsonResponse({'success': False, 'error': str(e)})
    
    return JsonResponse({'success': False, 'error': 'Invalid request method'})

def live_video_feed(request):
    """Alternative streaming endpoint for live camera"""
    global live_camera
    
    if live_camera is None:
        live_camera = LiveCamera()
    
    def generate():
        while True:
            frame = live_camera.get_latest_frame()
            if frame is not None:
                _, jpeg = cv2.imencode('.jpg', frame)
                frame_bytes = jpeg.tobytes()
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n\r\n')
            else:
                # Send a placeholder frame if no camera data
                placeholder = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(placeholder, 'Waiting for camera...', (150, 240), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                _, jpeg = cv2.imencode('.jpg', placeholder)
                frame_bytes = jpeg.tobytes()
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n\r\n')
            
            sleep(0.033)  # ~30 FPS
    
    return StreamingHttpResponse(generate(),
                                content_type='multipart/x-mixed-replace; boundary=frame')

def model_status(request):
    """Get information about the loaded model"""
    global live_camera
    
    if live_camera is None:
        return JsonResponse({
            'model_loaded': False,
            'info': 'Camera not initialized'
        })
    
    return JsonResponse({
        'model_loaded': live_camera.model_loaded,
        'info': live_camera.get_model_info()
    })
