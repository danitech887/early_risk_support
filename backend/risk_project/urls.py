from django.urls import include, path


urlpatterns = [path("api/", include("risk_engine.urls"))]
