// Integer hashes for decisions that must not depend on evaluation order (invariant 4).

// PCG output permutation used as a hash.
// Source: Jarzynski and Olano, "Hash Functions for GPU Rendering", JCGT 9(3), 2020, "pcg".
public uint pcgHash(uint value) {
    const uint state = value * 747796405u + 2891336453u;
    const uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

// A uniform value in [0, 1) from the top 24 bits of a hash.
public float hashToUnitFloat(uint hash) {
    return float(hash >> 8) * (1.0 / 16777216.0);
}

// The hashed decision of invariant 4: one value per ray and triangle, the same however often and in whatever order
// the ray query offers the candidate. Alpha tests and stochastic opacity both compare against it.
public float candidateHash(uint raySeed, uint instance, uint geometry, uint primitive) {
    return hashToUnitFloat(pcgHash(raySeed ^ pcgHash(instance ^ pcgHash(geometry ^ pcgHash(primitive)))));
}
