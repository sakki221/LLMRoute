"""Router lab: evaluate routing strategies offline on benchmarks with precomputed answers.

Nothing here calls a model. Each benchmark row already holds every model's score and cost
for one prompt, so a router is judged by looking up the row for the model it picked.
"""
