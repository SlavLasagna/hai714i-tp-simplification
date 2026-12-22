#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <queue>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>
#include <glm/glm.hpp>
#include <Eigen/Dense>

using Vertices = std::vector<glm::vec3>;
using Faces = std::vector<std::vector<int>>;

enum class Representative { Barycenter, QEM };

struct SimplifiedMesh {
    Vertices vertices;
    Faces faces;
    std::vector<int> vertexCluster;
};

struct Edge {
    float cost;
    int i, j, vi, vj; // vi, vj : vertices on insert
    bool operator>(const Edge& o) const {
        return cost > o.cost;
    }
};

// ex2
inline void computeBoundingBox(const Vertices& vertices, glm::vec3& bmin, glm::vec3& bmax) {
    bmin = glm::vec3(INFINITY);
    bmax = glm::vec3(-INFINITY);

    for (const auto& vertex : vertices) {
        bmin = glm::min(bmin, vertex);
        bmax = glm::max(bmax, vertex);
    }
}

inline glm::ivec3 getGridCoordinates(const glm::vec3& vertex, const glm::vec3& bmin, const float cellSize) {
    return {glm::floor((vertex - bmin) / cellSize)};
}

// ex3
inline int clusterVertices(const Vertices& vertices, int R, std::vector<int>& vertexCluster) {
    vertexCluster.assign(vertices.size(), 0);
    if (vertices.empty()) {
        return 0;
    }

    R = std::max(R, 1);

    glm::vec3 bmin, bmax;
    computeBoundingBox(vertices, bmin, bmax);
    const glm::vec3 L = bmax - bmin;

    float h = std::max({L.x, L.y, L.z}) / static_cast<float>(R);
    if (h <= 0.f) {
        h = 1.f;
    }

    std::unordered_map<std::uint64_t, int> cellToCluster;
    for (size_t i = 0; i < vertices.size(); ++i) {
        const glm::ivec3 coords = getGridCoordinates(vertices[i], bmin, h);
        const glm::ivec3 g = glm::clamp(coords, glm::ivec3(0), glm::ivec3(R - 1));

        const auto x = static_cast<std::uint64_t>(g.x);
        const auto y = static_cast<std::uint64_t>(g.y);
        const auto z = static_cast<std::uint64_t>(g.z);
        const std::uint64_t key = (x << 42) | (y << 21) | z;

        const int size = static_cast<int>(cellToCluster.size());
        const auto iter = cellToCluster.try_emplace(key, size).first;
        vertexCluster[i] = iter->second;
    }
    return static_cast<int>(cellToCluster.size());
}

// ex4
inline Vertices barycenters(const Vertices& vertices, const std::vector<int>& cluster, const int n) {
    std::vector<glm::dvec3> sum(n, glm::dvec3(0.0));
    std::vector<int> count(n, 0);

    for (size_t i = 0; i < vertices.size(); ++i) {
        sum[cluster[i]] += glm::dvec3(vertices[i]);
        ++count[cluster[i]];
    }

    Vertices result(n);
    for (int c = 0; c < n; ++c) {
        result[c] = glm::vec3(sum[c] / static_cast<double>(count[c]));
    }

    return result;
}

inline Eigen::Vector3d vec(const glm::vec3& v) {
    return Eigen::Vector3d(v.x, v.y, v.z);
}

// QEM
inline Vertices qemRepresentatives(const Vertices& vertices, const Faces& faces, const std::vector<int>& cluster, int n) {
    std::vector<Eigen::Matrix3d> A(n, Eigen::Matrix3d::Zero());
    std::vector<Eigen::Vector3d> b(n, Eigen::Vector3d::Zero());

    for (const auto& f : faces) {
        const Eigen::Vector3d p0 = vec(vertices[f[0]]);
        Eigen::Vector3d normal = (vec(vertices[f[1]]) - p0).cross(vec(vertices[f[2]]) - p0);
        const double length = normal.norm();
        if (length == 0.0) {
            continue;
        }

        normal /= length;
        const double area = 0.5 * length;
        const double d = -normal.dot(p0);

        for (int k = 0; k < 3; ++k) {
            const int c = cluster[f[k]];
            A[c] += area * normal * normal.transpose();
            b[c] += area * d * normal;
        }
    }

    const Vertices mean = barycenters(vertices, cluster, n);
    std::vector<float> radius(n, 0.f);
    for (size_t i = 0; i < vertices.size(); ++i) {
        radius[cluster[i]] = std::max(radius[cluster[i]], glm::distance(vertices[i], mean[cluster[i]]));
    }

    Vertices result = mean;
    for (int c = 0; c < n; ++c) {
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(A[c]);
        const Eigen::Vector3d values = solver.eigenvalues();
        const double largest = values.maxCoeff();
        if (largest <= 0.0) {
            continue;
        }

        const Eigen::Vector3d x0 = vec(mean[c]);
        const Eigen::Vector3d rhs = -b[c] - A[c] * x0;
        Eigen::Vector3d x = x0;
        for (int k = 0; k < 3; ++k) {
            const double value = values[k];
            if (value > 1e-3 * largest) {
                const auto eigenvector = solver.eigenvectors().col(k);
                x += eigenvector * (eigenvector.dot(rhs) / value);
            }
        }

        const glm::vec3 candidate{static_cast<float>(x[0]), static_cast<float>(x[1]), static_cast<float>(x[2])};
        if (glm::distance(candidate, mean[c]) <= radius[c]) {
            result[c] = candidate;
        }
    }
    return result;
}

inline void removeUnusedVertices(Vertices& vertices, Faces& faces) {
    std::vector<int> remap(vertices.size(), -1);
    Vertices kept;
    for (auto& face : faces)
        for (int& vertex : face) {
            if (remap[vertex] < 0) {
                remap[vertex] = int(kept.size());
                kept.push_back(vertices[vertex]);
            }
            vertex = remap[vertex];
        }
    vertices = std::move(kept);
}

// ex5
inline Faces rebuildFaces(const Faces& faces, const std::vector<int>& cluster) {
    Faces result;
    std::set<std::array<int, 3>> seen;
    for (const auto& face : faces) {
        const int a = cluster[face[0]], b = cluster[face[1]], c = cluster[face[2]];
        if (a == b || b == c || a == c) {
            continue;
        }

        std::array<int, 3> key{a, b, c};
        std::sort(key.begin(), key.end());
        if (seen.insert(key).second) {
            result.push_back({a, b, c});
        }
    }
    return result;
}

inline SimplifiedMesh vertexClustering(const Vertices& points, const Faces& faces, int R,
                                       Representative method) {
    SimplifiedMesh out;
    const int n = clusterVertices(points, R, out.vertexCluster);
    out.vertices = method == Representative::QEM
                 ? qemRepresentatives(points, faces, out.vertexCluster, n)
                 : barycenters(points, out.vertexCluster, n);
    out.faces = rebuildFaces(faces, out.vertexCluster);
    removeUnusedVertices(out.vertices, out.faces);
    return out;
}

inline std::set<int> neighbors(std::vector<std::set<int>> incident, Faces faces, int vertex) {
    std::set<int> result;
    for (int face : incident[vertex]) {
        for (int neighbor : faces[face]) {
            if (neighbor != vertex) {
                result.insert(neighbor);
            }
        }
    }
    return result;
}

inline void push(Vertices &vertices, std::vector<int> &version, std::priority_queue<Edge, std::vector<Edge>, std::greater<Edge>> &queue, int i, int j) {
    const glm::vec3 d = vertices[i] - vertices[j];
    queue.push({glm::dot(d, d), i, j, version[i], version[j]});
}

// 5.3 bonus
inline SimplifiedMesh edgeCollapse(Vertices vertices, Faces faces, size_t targetFaces) {
    std::priority_queue<Edge, std::vector<Edge>, std::greater<Edge>> queue;
    std::vector<int> version(vertices.size(), 0);
    std::vector<std::set<int>> incident(vertices.size());
    std::vector<bool> alive(faces.size(), true);

    for (size_t f = 0; f < faces.size(); ++f) {
        for (int v : faces[f]) {
            incident[v].insert(static_cast<int>(f));
        }
    }

    int vertexCount = static_cast<int>(vertices.size());
    for (int vertex = 0; vertex < vertexCount; ++vertex) {
        for (int neighbor : neighbors(incident, faces, vertex)) {
            if (vertex < neighbor) {
                push(vertices, version, queue, vertex, neighbor);
            }
        }
    }

    size_t faceCount = faces.size();
    while (faceCount > targetFaces && !queue.empty()) {
        const Edge e = queue.top();
        queue.pop();
        if (e.vi != version[e.i] || e.vj != version[e.j]) {
            continue;
        }

        std::vector<int> shared;
        for (int f : incident[e.i]) {
            if (incident[e.j].count(f)) {
                shared.push_back(f);
            }
        }
        if (shared.empty()) {
            continue;
        }

        const std::set<int> iNeighbors = neighbors(incident, faces, e.i);
        const std::set<int> jNeighbors = neighbors(incident, faces, e.j);

        size_t common = 0;
        for (int v : iNeighbors) {
            common += jNeighbors.count(v);
        }

        if (common != shared.size()) {
            continue;
        }

        const glm::vec3 mid = 0.5f * (vertices[e.i] + vertices[e.j]);
        bool flips = false;
        for (int v : {e.i, e.j}) {
            for (int f : incident[v]) {
                if (std::find(shared.begin(), shared.end(), f) != shared.end()) {
                    continue;
                }

                glm::vec3 p[3], q[3];
                for (int k = 0; k < 3; ++k) {
                    p[k] = vertices[faces[f][k]];
                    q[k] = faces[f][k] == v ? mid : p[k];
                }

                const glm::vec3 before = glm::cross(p[1] - p[0], p[2] - p[0]);
                const glm::vec3 after = glm::cross(q[1] - q[0], q[2] - q[0]);
                if (glm::dot(before, after) < 0.f) {
                    flips = true;
                }
            }
        }

        if (flips) {
            continue;
        }

        vertices[e.i] = mid;
        for (int f : shared) {
            alive[f] = false;
            --faceCount;
            for (int v : faces[f]) {
                incident[v].erase(f);
            }
        }

        for (int f : incident[e.j]) {
            for (int& v : faces[f]) {
                if (v == e.j) {
                    v = e.i;
                }
            }
            incident[e.i].insert(f);
        }

        incident[e.j].clear();
        ++version[e.i];
        ++version[e.j];

        for (int neighbor : neighbors(incident, faces, e.i)) {
            push(vertices, version, queue, e.i, neighbor);
        }
    }

    SimplifiedMesh out;
    for (size_t f = 0; f < faces.size(); ++f) {
        if (alive[f]) {
            out.faces.push_back(faces[f]);
        }
    }

    out.vertices = std::move(vertices);
    removeUnusedVertices(out.vertices, out.faces);

    return out;
}

inline void writeOBJ(const std::string& path, const Vertices& points, const Faces& faces) {
    std::ofstream file(path);
    for (const auto& p : points) {
        file << "v " << p.x << ' ' << p.y << ' ' << p.z << '\n';
    }
    for (const auto& f : faces) {
        file << "f " << f[0] + 1 << ' ' << f[1] + 1 << ' ' << f[2] + 1 << '\n';
    }
}