// The emitters' light BVH as shaders walk it (plan: Light selection, the target stage; the design notes;
// decision 0024): one importance function, used by both sampling and the PMF query, so the two can't disagree. Written
// to match scene/LightBvh.cpp operation for operation; the host copy is the tests' oracle.

#include "shared/Scene.h"

// The largest float below 1.
static const float kOneMinusEpsilon = asfloat(0x3F7FFFFFU);

// cos(θ_a − θ_b), or 1 when θ_a ≤ θ_b: the angle can't go below zero.
float cosSubClamped(float sinA, float cosA, float sinB, float cosB) {
    if (cosA > cosB) {
        return 1.0;
    }
    return cosA * cosB + sinA * sinB;
}

// sin(θ_a − θ_b), or 0 when θ_a ≤ θ_b.
float sinSubClamped(float sinA, float cosA, float sinB, float cosB) {
    if (cosA > cosB) {
        return 0.0;
    }
    return sinA * cosB - cosA * sinB;
}

float sinFromCos(float c) {
    return sqrt(max(0.0, 1.0 - c * c));
}

// How much a node may contribute at `point`, for a receiver whose geometric normal is `normal` (one-sided: a node
// wholly below its horizon scores 0), or anywhere around the point when `normal` is zero. Zero where no emitter below
// can reach the point.
// Source: pbrt-v4, CompactLightBounds::Importance, with the distance clamp as (‖diagonal‖ / 2)² and a one-sided
// receiver (decision 0024).
float lightNodeImportance(GpuLightNode node, float3 point, float3 normal) {
    return lightNodeImportance(node, point, normal, 0.0);
}

// The same for a receiver anywhere within `receiverRadius` of `point` (the light grid's cells): the node's bounding
// sphere grows by that radius, since a direction from any receiver in that ball to any emitter in the node lies inside
// the grown sphere as seen from `point`. So a node scores 0 only if no emitter in it can reach any point of the ball.
// Radius 0 is the point query, operation for operation.
float lightNodeImportance(GpuLightNode node, float3 point, float3 normal, float receiverRadius) {
    const float3 center = (node.boundsMin + node.boundsMax) * 0.5;
    const float3 diagonal = node.boundsMax - node.boundsMin;
    const float3 fromNode = point - center;
    const float distanceSquared = dot(fromNode, fromNode);
    const float nodeRadiusSquared = dot(diagonal, diagonal) * 0.25;
    const float grownRadius = sqrt(nodeRadiusSquared) + receiverRadius;
    const float radiusSquared = receiverRadius > 0.0 ? grownRadius * grownRadius : nodeRadiusSquared;
    // Clamped so a point next to (or inside) the node doesn't blow its importance up.
    const float clampedSquared = max(distanceSquared, radiusSquared);
    if (!(distanceSquared > radiusSquared)) {
        // Inside the node's bounding sphere, every direction is possible: only power and distance count.
        return node.power / clampedSquared;
    }
    const float3 wi = fromNode * (1.0 / sqrt(distanceSquared)); // from the node toward the point

    // θ_b: the bounding sphere's angular radius seen from the point.
    const float sinThetaB = sqrt(radiusSquared / distanceSquared);
    const float cosThetaB = sinFromCos(sinThetaB);

    // θ': the smallest angle any emitter's normal can make with the direction to the point, past θ_o and θ_b.
    float cosThetaW = dot(node.axis, wi);
    if ((node.flags & VCPT_LIGHT_NODE_TWO_SIDED) != 0) {
        cosThetaW = abs(cosThetaW);
    }
    const float sinThetaW = sinFromCos(cosThetaW);
    const float sinThetaO = sinFromCos(node.cosThetaO);
    const float cosThetaX = cosSubClamped(sinThetaW, cosThetaW, sinThetaO, node.cosThetaO);
    const float sinThetaX = sinSubClamped(sinThetaW, cosThetaW, sinThetaO, node.cosThetaO);
    const float cosThetaP = cosSubClamped(sinThetaX, cosThetaX, sinThetaB, cosThetaB);
    if (cosThetaP <= node.cosThetaE) {
        return 0.0;
    }
    float importance = node.power * cosThetaP / clampedSquared;

    // θ'_i at a surface: the smallest angle between the normal and a direction into the node's sphere. One-sided: a
    // node wholly below the horizon can't light the point.
    if (any(normal != float3(0.0))) {
        const float cosThetaI = -dot(wi, normal);
        const float cosThetaPI = cosSubClamped(sinFromCos(cosThetaI), cosThetaI, sinThetaB, cosThetaB);
        if (!(cosThetaPI > 0.0)) {
            return 0.0;
        }
        importance *= cosThetaPI;
    }
    return max(importance, 0.0);
}

bool isLeaf(GpuLightNode node) {
    return (node.flags & VCPT_LIGHT_NODE_LEAF) != 0;
}

// The light BVH's choice at a point. pmf is 0 when nothing was chosen.
struct LightBvhChoice {
    uint emitter;
    float pmf;
};

// An emitter chosen from the root with probability proportional to each child's importance, u rescaled at each
// level; pmf 0 when every importance on the way is zero. `nodes` must hold at least the root.
// Source: pbrt-v4, BVHLightSampler::Sample.
LightBvhChoice sampleLightBvh(GpuLightNode* nodes, float3 point, float3 normal, float u) {
    return sampleLightBvh(nodes, point, normal, u, 0.0);
}

// The same for a receiver anywhere within `receiverRadius` of `point` (lightNodeImportance).
LightBvhChoice sampleLightBvh(GpuLightNode* nodes, float3 point, float3 normal, float u, float receiverRadius) {
    LightBvhChoice choice;
    choice.emitter = 0;
    choice.pmf = 0.0;
    const GpuLightNode root = nodes[0];
    if (isLeaf(root)) {
        // A single emitter: chosen wherever it can contribute.
        if (lightNodeImportance(root, point, normal, receiverRadius) > 0.0) {
            choice.emitter = root.index;
            choice.pmf = 1.0;
        }
        return choice;
    }
    uint index = 0;
    GpuLightNode node = root;
    float pmf = 1.0;
    // The build keeps every leaf within 64 levels (the trails' width). The chosen child, loaded to weigh it, becomes
    // the next level's node without loading it again.
    for (uint depth = 0; depth < 64; ++depth) {
        if (isLeaf(node)) {
            choice.emitter = node.index;
            choice.pmf = pmf;
            return choice;
        }
        const uint left = index + 1;
        const uint right = node.index;
        const GpuLightNode leftNode = nodes[left];
        const GpuLightNode rightNode = nodes[right];
        const float importanceLeft = lightNodeImportance(leftNode, point, normal, receiverRadius);
        const float importanceRight = lightNodeImportance(rightNode, point, normal, receiverRadius);
        const float sum = importanceLeft + importanceRight;
        if (!(sum > 0.0)) {
            return choice;
        }
        const float pLeft = importanceLeft / sum;
        if (u < pLeft) {
            u = min(u / pLeft, kOneMinusEpsilon);
            pmf *= pLeft;
            index = left;
            node = leftNode;
        } else {
            const float pRight = importanceRight / sum;
            u = min((u - pLeft) / pRight, kOneMinusEpsilon);
            pmf *= pRight;
            index = right;
            node = rightNode;
        }
    }
    return choice;
}

// The probability sampleLightBvh picks `emitter` at this point: the walk along its trail, multiplying the same
// probabilities. Zero for an emitter outside the tree or one the walk can't reach.
// Source: pbrt-v4, BVHLightSampler::PMF.
float lightBvhPmf(GpuLightNode* nodes, uint2* trails, float3 point, float3 normal, uint emitter) {
    return lightBvhPmf(nodes, trails, point, normal, emitter, 0.0);
}

// The same for a receiver anywhere within `receiverRadius` of `point` (lightNodeImportance).
float lightBvhPmf(GpuLightNode* nodes, uint2* trails, float3 point, float3 normal, uint emitter,
                  float receiverRadius) {
    const GpuLightNode root = nodes[0];
    if (isLeaf(root)) {
        return root.index == emitter && lightNodeImportance(root, point, normal, receiverRadius) > 0.0 ? 1.0 : 0.0;
    }
    const uint2 trail = trails[emitter];
    uint index = 0;
    GpuLightNode node = root;
    float pmf = 1.0;
    for (uint depth = 0; depth < 64; ++depth) {
        if (isLeaf(node)) {
            return node.index == emitter ? pmf : 0.0;
        }
        const uint left = index + 1;
        const uint right = node.index;
        const GpuLightNode leftNode = nodes[left];
        const GpuLightNode rightNode = nodes[right];
        const float importanceLeft = lightNodeImportance(leftNode, point, normal, receiverRadius);
        const float importanceRight = lightNodeImportance(rightNode, point, normal, receiverRadius);
        const float sum = importanceLeft + importanceRight;
        if (!(sum > 0.0)) {
            return 0.0;
        }
        const uint bit = ((depth < 32 ? trail.x : trail.y) >> (depth & 31U)) & 1U;
        pmf *= (bit != 0 ? importanceRight : importanceLeft) / sum;
        index = bit != 0 ? right : left;
        node = bit != 0 ? rightNode : leftNode;
    }
    return 0.0;
}
