#include "polyscope/polyscope.h"
#include "polyscope/surface_mesh.h"
#include "obj_reader.h"
#include "simplification.h"

#include <chrono>
#include <cstdio>
#include <iostream>

static Vertices vertices;
static Faces faces;
static int resolution = 32;
static int method = 0; // 0 barycentre, 1 qem, 2 edge collapse
static float keepRatio = 0.1f;
static std::string status;

static SimplifiedMesh simplify(int R, double& ms) {
    const auto start = std::chrono::steady_clock::now();

    SimplifiedMesh s;
    if (method == 2) {
        s = edgeCollapse(vertices, faces, keepRatio * faces.size());
    } else if (method == 1) {
        s = vertexClustering(vertices, faces, R, Representative::QEM);
    } else {
        s = vertexClustering(vertices, faces, R, Representative::Barycenter);
    }

    ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    return s;
}

static void update() {
    double ms = 0;
    const SimplifiedMesh s = simplify(resolution, ms);

    // ex3
    polyscope::SurfaceMesh* input = polyscope::getSurfaceMesh("input mesh");

    if (!s.vertexCluster.empty()) {
        std::vector<float> ids(s.vertexCluster.begin(), s.vertexCluster.end());
        for (float& id : ids) {
            id = static_cast<float>((static_cast<int>(id) * 7919) % 997);
        }
        input->addVertexScalarQuantity("cluster id", ids)->setColorMap("turbo")->setEnabled(true);
    } else {
        input->removeQuantity("cluster id");
    }

    // ex6
    glm::vec3 bmin, bmax;
    computeBoundingBox(vertices, bmin, bmax);
    auto* result = polyscope::registerSurfaceMesh("simplified mesh", s.vertices, s.faces);
    result->setPosition(glm::vec3(1.2f * (bmax.x - bmin.x), 0.f, 0.f));
    result->setEdgeWidth(1.0);

    char text[256];
    std::string format = "vertex : %zu -> %zu\nface : %zu -> %zu\ntime : %.2f ms";
    std::snprintf(text, sizeof(text), format.data(), vertices.size(), s.vertices.size(), faces.size(), s.faces.size(), ms);
    status = text;
}

// 5.1
static void runExperiments() {
    const std::string name = method == 1 ? "qem" : "barycentre";
    std::ofstream csv("stats_" + name + ".csv");
    csv << "R,V_initial,V_final,F_initial,F_final,rho_V,rho_F,temps_ms\n";
    for (int R : {8, 16, 32, 64, 128}) {
        double ms = 0;
        const SimplifiedMesh s = simplify(R, ms);
        csv << R << ',' << vertices.size() << ',' << s.vertices.size() << ',';
        csv << faces.size() << ',' << s.faces.size() << ',';
        csv << 1.0 - static_cast<double>(s.vertices.size()) / vertices.size() << ',';
        csv << 1.0 - static_cast<double>(s.faces.size()) / faces.size() << ',' << ms << '\n';
        writeOBJ(name + "_R" + std::to_string(R) + ".obj", s.vertices, s.faces);
    }
    status = "Fichiers stats et OBJ ecrits dans le dossier courant";
}

void callback() {
    ImGui::PushItemWidth(150);
    bool changed = false;
    changed |= ImGui::RadioButton("Barycentre", &method, 0);
    changed |= ImGui::RadioButton("QEM", &method, 1);
    changed |= ImGui::RadioButton("Edge collapse", &method, 2);

    if (method == 2) {
        ImGui::SliderFloat("Faces gardees", &keepRatio, 0.01f, 1.0f, "%.2f");
    } else {
        changed |= ImGui::SliderInt("Resolution R", &resolution, 2, 256);
    }

    if (ImGui::Button("Simplifier") || changed) {
        update();
    }
    if (method != 2 && ImGui::Button("Lancer les experiences")) {
        runExperiments();
    }

    ImGui::TextUnformatted(status.c_str());
    ImGui::PopItemWidth();
}

int main(int argc, char** argv) {
    polyscope::options::autocenterStructures = false;
    polyscope::view::windowWidth = 1024;
    polyscope::view::windowHeight = 1024;
    polyscope::init();

    readOBJ(argc > 1 ? argv[1] : "../data/mesh/bunny.obj", vertices, faces);

    // ex1
    glm::vec3 bmin, bmax;
    computeBoundingBox(vertices, bmin, bmax);
    const glm::vec3 L = bmax - bmin;
    std::cout << "vertices : " << vertices.size() << std::endl;
    std::cout << "faces : " << faces.size() << std::endl;
    std::cout << "bouding box : " << L.x << " x " << L.y << " x " << L.z << std::endl;

    polyscope::registerSurfaceMesh("input mesh", vertices, faces);
    polyscope::state::userCallback = callback;
    update();
    polyscope::view::resetCameraToHomeView();
    polyscope::show();
    return 0;
}
