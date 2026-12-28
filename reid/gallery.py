"""Long-term memory of what each person looks like."""

from collections import deque

import numpy as np


class Person:
    def __init__(self, person_id, max_vectors):
        self.id = person_id
        self.vectors = deque(maxlen=max_vectors)
        self.last_seen = 0


class Gallery:
    """
    max_vectors: appearance vectors kept per person (oldest dropped first).
    max_age:     forget people unseen for this many frames (None = never).
    """

    def __init__(self, max_vectors=20, max_age=None):
        self.max_vectors = max_vectors
        self.max_age = max_age
        self.people = {}
        self._next_id = 1

    def new_person(self):
        person = Person(self._next_id, self.max_vectors)
        self.people[person.id] = person
        self._next_id += 1
        return person

    def similarity(self, vectors, person):
        """Cosine similarity between a new track's vectors and a stored person.

        Each new vector is scored by its 3 closest stored ones, so a person only
        has to resemble some saved views, but one lucky match is not enough.
        """
        sims = np.sort(np.asarray(vectors) @ np.asarray(person.vectors).T, axis=1)
        return float(sims[:, -3:].mean())

    def find(self, vectors, unseen_since, threshold, margin):
        """Best match for a new track, or None if nobody is convincing.

        Only people last seen before frame `unseen_since` qualify: anyone visible
        alongside the new track must be somebody else.
        """
        scored = sorted(
            ((self.similarity(vectors, p), p) for p in self.people.values()
             if p.vectors and p.last_seen < unseen_since),
            key=lambda sp: sp[0], reverse=True)
        if not scored or scored[0][0] < threshold:
            return None
        if len(scored) > 1 and scored[0][0] - scored[1][0] < margin:
            return None  # two people fit about equally well: don't guess
        return scored[0]

    def expire(self, frame_id):
        if self.max_age is not None:
            self.people = {i: p for i, p in self.people.items()
                           if frame_id - p.last_seen <= self.max_age}
