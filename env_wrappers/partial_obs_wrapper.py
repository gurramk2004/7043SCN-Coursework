"""
Partial Observability Wrapper — Variant 4 (16696369 mod 7 = 4)
==============================================================
This module restricts the standard Chef's Hat observation to simulate
genuine partial observability, forcing agents to rely on memory rather
than the full game state.

Restrictions applied
---------------------
1. **Board hidden** : The board / table-top (last play) is zeroed out.
   The agent cannot directly see what cards were last played.
2. **Score hidden** : Cumulative score information is stripped.
3. **Only own hand retained** : The agent sees only its own hand (11 cards max,
   values 0-13 normalised to [0,1]).

Full observation layout (before restriction)
---------------------------------------------
  hand   : 11 values  (indices  0..10)
  board  : 17 values  (indices 11..27)
  ----
  Total  :  28 floats  → observations["hand"] + observations["board"]

Restricted observation  (14 floats)
------------------------------------
  hand           : 11 values
  hand_size_hint :  1 value  (normalised #cards left / 11)
  zeros×2        :  2 zeros  (keeps the array length stable at 14)

The reduced state is 14-dimensional, clearly documented below.
"""

import numpy as np


HAND_SIZE = 11       # maximum cards in hand
BOARD_SIZE = 17      # board / table slots
FULL_OBS_SIZE = HAND_SIZE + BOARD_SIZE   # 28
REDUCED_OBS_SIZE = 14                    # restricted observation size


def apply_partial_obs(observations: dict) -> np.ndarray:
    """
    Convert a full Chef's Hat observation dict into a restricted numpy array.

    Restriction logic
    -----------------
    * Hand cards are retained (normalised by dividing by 13).
    * The number of cards in hand is encoded as a normalised 'hint'
      (n_cards / HAND_SIZE).
    * Board information is COMPLETELY REMOVED (zeroed out) so the agent
      cannot infer what was last played without memory.
    * Two padding zeros keep the vector at REDUCED_OBS_SIZE = 14.

    Parameters
    ----------
    observations : dict
        Raw observation dict from the Room, containing 'hand' and 'board'.

    Returns
    -------
    np.ndarray of shape (REDUCED_OBS_SIZE,) = (14,), dtype float32
    """
    hand = np.array(observations["hand"], dtype=np.float32)
    # Normalise card values to [0, 1]
    hand_norm = hand / 13.0

    # Pad hand to fixed length (HAND_SIZE) in case fewer cards are held
    padded_hand = np.zeros(HAND_SIZE, dtype=np.float32)
    n = min(len(hand_norm), HAND_SIZE)
    padded_hand[:n] = hand_norm[:n]

    # Encode how many cards the agent currently holds (normalised 0→1)
    n_cards_hint = np.array([n / HAND_SIZE], dtype=np.float32)

    # Two explicit zero-padding slots (where board info WOULD be)
    # This makes it visually clear that info was removed.
    explicit_zeros = np.zeros(2, dtype=np.float32)

    restricted_obs = np.concatenate([padded_hand, n_cards_hint, explicit_zeros])
    assert restricted_obs.shape == (REDUCED_OBS_SIZE,), (
        f"Expected ({REDUCED_OBS_SIZE},), got {restricted_obs.shape}"
    )
    return restricted_obs


class PartialObsWrapper:
    """
    A stateless wrapper that applies the partial-observability filter.

    Usage
    -----
    In your agent's ``request_action`` method, instead of using the raw
    ``observations`` dict, call::

        obs = PartialObsWrapper.transform(observations)

    The resulting array has shape ``(REDUCED_OBS_SIZE,)`` = ``(14,)`` and
    contains only the agent's own hand plus a card-count hint.
    """

    obs_size: int = REDUCED_OBS_SIZE   # 14

    @staticmethod
    def transform(observations: dict) -> np.ndarray:
        """Apply the partial-observability filter."""
        return apply_partial_obs(observations)

    @staticmethod
    def describe() -> str:
        """Human-readable description of the restriction."""
        return (
            "Partial Observability Restriction (Variant 4)\n"
            "----------------------------------------------\n"
            f"Full observation size : {FULL_OBS_SIZE}  (hand={HAND_SIZE} + board={BOARD_SIZE})\n"
            f"Restricted obs size   : {REDUCED_OBS_SIZE}\n"
            "Removed information   : board/table-top state (last play), scores\n"
            "Retained information  : own hand cards (normalised), cards-in-hand hint\n"
            "Rationale             : Without board visibility the agent cannot\n"
            "                        observe what was played last. An MLP has no\n"
            "                        mechanism to reconstruct this; an LSTM can\n"
            "                        integrate information across time steps to\n"
            "                        infer it from the sequence of its own observations."
        )
