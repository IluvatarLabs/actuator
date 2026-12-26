# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""Studio's jobs: the kinds a request can ask for, what must be ready first, and the store."""

from actuator.runtime._process import pgid_alive
from actuator.server.jobs.guards import refuse_unequipped as refuse_unequipped
from actuator.server.jobs.kinds import (
    KINDS as KINDS,
    _validate_gguf_file_arg as _validate_gguf_file_arg,
    _validate_local_gguf_file as _validate_local_gguf_file,
    _validate_model_source as _validate_model_source,
    job_request as job_request,
)
from actuator.server.jobs.store import Job as Job, JobStore as JobStore

_started = pgid_alive
