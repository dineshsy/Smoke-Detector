from django.urls import path
from . import views

urlpatterns = [
    path('', views.index, name='index'),
    path('alerts', views.alertsList, name='alerts'),
    path('stream/<int:pk>', views.stream, name='stream'),
    path('delete/<int:pk>', views.deleteSample, name='delete'),
    path('live/', views.live_stream, name='live_stream'),
    path('process_frame/', views.process_frame, name='process_frame'),
    path('live_feed/', views.live_video_feed, name='live_feed'),
    path('model_status/', views.model_status, name='model_status'),
]