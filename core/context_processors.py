"""
Context processors for the core app.
These functions add variables to the template context for all templates.
"""

from django.conf import settings


def site_config(request):
    """
    Add site configuration variables to the template context.
    This context processor provides common site-wide variables.
    """
    return {
        'SITE_NAME': getattr(settings, 'SITE_NAME', 'Django Face Recognition App'),
        'SITE_DESCRIPTION': getattr(settings, 'SITE_DESCRIPTION', 'Face Recognition Attendance System'),
        'DEBUG': settings.DEBUG,
        'STATIC_URL': settings.STATIC_URL,
        'MEDIA_URL': settings.MEDIA_URL,
    }