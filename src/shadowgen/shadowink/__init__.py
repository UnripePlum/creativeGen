"""Shadow-conditioned line drawing: a module we train ourselves on top of Stable Diffusion 2 base.

Condition: a gray blob (the cast shadow) and a lighter blob (the object) on white paper.
Output: the same picture plus a few ink strokes that turn the blob into the prompted subject.

Training pairs come from human sketches (Quick, Draw!, CC BY 4.0): the closed body outline of a
sketch is filled gray and removed, the remaining strokes stay as ink.

Modules (dependencies point downwards)
--------------------------------------
``quickdraw``   download and read sketches
``pairs``       strokes -> (condition, target) images; pure numpy / PIL
``dataset``     stateless torch dataset over ``pairs``
``lora``        low-rank adapters for linear layers
``cond_unet``   UNet with extra condition channels + adapters; save / load of the trained part
``diffusion``   text / latent encoding, training loss, sampler
``ink``         generated image -> ink layer -> composite on the rendered scene
``render``      run the module on rendered scenes
``rank``        CLIP leaderboard of the sampled drawings (ordering only)
"""
