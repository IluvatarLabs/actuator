"""Actuator's local web app: static files served by ``actuator serve`` from ``static/``.

The app is plain HTML, CSS and JavaScript with no build step. It talks only to the
Job API v0 and renders the documents that API returns; it holds no training, evaluation or
acceptance logic. This package exists so the server can locate ``static/`` through
``importlib.resources``.
"""
