# Kitten-D Spec Document

Architecture:
[x]Diffusion Block Transformer at core
[x]MoE for efficiency -> wird zu MoME (ultramemv2)
[ ]Looping for reasoning -> i will do!
[ ]implimenting sleep framework for cl -> maybe but hard
[ ]fast and slow weights and paths (look at HOPE for inspo)
[ ]look at CTM for inspo on looping
[ ]elegibility trace for cl
[ ]Gate (for cl) -> ye but idk how
[ ]base detectors (hard wired signals for rewarding and punishing) -> ofc


inputs:
text for the first prototype, later images and audio as well

outputs:
text for the first prototype, later (maybe) images and audio as well

target: beat lfm2.5 750M base

1.part .
result: diffusion Blocks is way worse than baseline transformer. will not make it into final architecture as is.

new ways:
[x] conv blocks for looping => i like but not like it was implimented
[x] hybrid attention => i like
[x] research results S ranks => may copy some
[x] research results A ranks => kinda