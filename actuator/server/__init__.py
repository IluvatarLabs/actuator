"""``actuator serve`` — the local Job API the web app consumes.

One engine, two front ends: the API is the only seam the web
app uses, the CLI stays the reference client, and the server owns no logic —
every job is a subprocess of the installed CLI and every document is read
through the readers ``actuator explain`` uses, or passed through as the CLI wrote or printed
it. Base tier: standard library plus the base install.
"""
