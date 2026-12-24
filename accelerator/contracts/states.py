"""Execution lifecycle states (issue FlossWare/thinkpad-p1-gen8#26).

Terminal states are final: once a request reaches one, no further
transitions occur and the result (or error) is immutable.

Implementations may skip non-applicable intermediate states -- the direct
scheduler goes SUBMITTED -> RUNNING -> COMPLETED/FAILED, a bounded FIFO
scheduler uses QUEUED as well.  What they may NOT do is invent states,
transition out of a terminal state, or report COMPLETED for work that was
rejected, cancelled, expired, or executed on a different device than
requested.
"""
from __future__ import annotations

from enum import Enum


class ExecutionState(Enum):
    """Lifecycle states of one execution request."""

    SUBMITTED = 'submitted'      # handed to the scheduler, admission not yet decided
    ACCEPTED = 'accepted'        # admitted; may or may not be queued depending on policy
    QUEUED = 'queued'            # waiting for a dispatch slot
    RUNNING = 'running'          # backend is executing the request
    COMPLETED = 'completed'      # terminal: result available
    REJECTED = 'rejected'        # terminal: admission refused (e.g. unsupported model)
    CANCELLED = 'cancelled'      # terminal: cancelled before dispatch or during run
    EXPIRED = 'expired'          # terminal: deadline passed before dispatch
    FAILED = 'failed'            # terminal: backend raised; request never produced a result


#: States from which no transition out is legal.
TERMINAL_STATES = frozenset({
    ExecutionState.COMPLETED,
    ExecutionState.REJECTED,
    ExecutionState.CANCELLED,
    ExecutionState.EXPIRED,
    ExecutionState.FAILED,
})

#: Legal transitions.  Keys are the "from" state; values the states that may
#: follow it.  SUBMITTED -> REJECTED covers admission refusal; QUEUED ->
#: EXPIRED/CANCELLED covers queue-time expiry/cancellation; RUNNING ->
#: CANCELLED requires the backend to support cooperative cancellation.
LEGAL_TRANSITIONS = {
    ExecutionState.SUBMITTED: frozenset({ExecutionState.ACCEPTED,
                                         ExecutionState.RUNNING,
                                         ExecutionState.REJECTED}),
    ExecutionState.ACCEPTED: frozenset({ExecutionState.QUEUED,
                                        ExecutionState.RUNNING,
                                        ExecutionState.REJECTED}),
    ExecutionState.QUEUED: frozenset({ExecutionState.RUNNING,
                                      ExecutionState.CANCELLED,
                                      ExecutionState.EXPIRED}),
    ExecutionState.RUNNING: frozenset({ExecutionState.COMPLETED,
                                       ExecutionState.FAILED,
                                       ExecutionState.CANCELLED}),
    ExecutionState.COMPLETED: frozenset(),
    ExecutionState.REJECTED: frozenset(),
    ExecutionState.CANCELLED: frozenset(),
    ExecutionState.EXPIRED: frozenset(),
    ExecutionState.FAILED: frozenset(),
}


def is_terminal(state: ExecutionState) -> bool:
    """True when *state* admits no further transitions."""
    return state in TERMINAL_STATES


def transition_allowed(from_state: ExecutionState,
                       to_state: ExecutionState) -> bool:
    """True when *from_state* -> *to_state* is a legal transition."""
    return to_state in LEGAL_TRANSITIONS[from_state]
