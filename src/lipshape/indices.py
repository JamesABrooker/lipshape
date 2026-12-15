"""MediaPipe Face Landmarker indices used by lipshape.

All indices refer to the 478-point MediaPipe face mesh (468 face points
plus 10 iris points). "Left" and "right" are the *subject's* left and
right, not the image's: the subject's right side appears on the image's
left in an unmirrored video.
"""

from __future__ import annotations

N_LANDMARKS = 478
N_BLENDSHAPES = 52

# Lip contours, each ordered as a closed loop starting at the subject's
# right mouth corner, going along the lower lip to the left corner, then
# back along the upper lip.
LIPS_OUTER: tuple[int, ...] = (
    61,
    146,
    91,
    181,
    84,
    17,
    314,
    405,
    321,
    375,  # lower lip, R -> L
    291,
    409,
    270,
    269,
    267,
    0,
    37,
    39,
    40,
    185,  # upper lip, L -> R
)
LIPS_INNER: tuple[int, ...] = (
    78,
    95,
    88,
    178,
    87,
    14,
    317,
    402,
    318,
    324,  # lower lip, R -> L
    308,
    415,
    310,
    311,
    312,
    13,
    82,
    81,
    80,
    191,  # upper lip, L -> R
)

# All 40 lip points (same set as MediaPipe's FACEMESH_LIPS), sorted.
LIPS_ALL: tuple[int, ...] = tuple(sorted(LIPS_OUTER + LIPS_INNER))

# Named single points.
UPPER_LIP_INNER = 13
LOWER_LIP_INNER = 14
UPPER_LIP_OUTER = 0
LOWER_LIP_OUTER = 17
MOUTH_CORNER_RIGHT = 61  # subject's right
MOUTH_CORNER_LEFT = 291  # subject's left
CHIN = 152
NOSE_TIP = 1
EYE_OUTER_RIGHT = 33  # subject's right
EYE_OUTER_LEFT = 263  # subject's left
EYE_INNER_RIGHT = 133
EYE_INNER_LEFT = 362

NAMED_POINTS: dict[str, int] = {
    "upper_lip_inner": UPPER_LIP_INNER,
    "lower_lip_inner": LOWER_LIP_INNER,
    "upper_lip_outer": UPPER_LIP_OUTER,
    "lower_lip_outer": LOWER_LIP_OUTER,
    "mouth_corner_right": MOUTH_CORNER_RIGHT,
    "mouth_corner_left": MOUTH_CORNER_LEFT,
    "chin": CHIN,
    "nose_tip": NOSE_TIP,
    "eye_outer_right": EYE_OUTER_RIGHT,
    "eye_outer_left": EYE_OUTER_LEFT,
    "eye_inner_right": EYE_INNER_RIGHT,
    "eye_inner_left": EYE_INNER_LEFT,
}

# Points that move little during speech, used to remove head pose.
# Deliberately excludes the lips, jaw and nose tip.
RIGID_FOREHEAD: tuple[int, ...] = (10, 151, 9)
RIGID_NOSE_BRIDGE: tuple[int, ...] = (168, 6, 197)
RIGID_EYE_CORNERS: tuple[int, ...] = (
    EYE_OUTER_RIGHT,
    EYE_INNER_RIGHT,
    EYE_INNER_LEFT,
    EYE_OUTER_LEFT,
)
# Not in RIGID: these sit on the face outline, which MediaPipe moves when the jaw
# opens. On 1,520 KMSAV clips they had twice the residual of the other rigid points,
# and leaving them out halved how much mouth opening leaked into the alignment
# (see docs/alignment.md).
RIGID_TEMPLES: tuple[int, ...] = (21, 251)

RIGID: tuple[int, ...] = RIGID_FOREHEAD + RIGID_NOSE_BRIDGE + RIGID_EYE_CORNERS
