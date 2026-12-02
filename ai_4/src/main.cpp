#include <SFML/Graphics.hpp>
#include <imgui.h>
#include <imgui-SFML.h>

#include <iostream>
#include <optional>
#include <random>
#include <cmath>
#include <algorithm>

// Расстояние между цветами
float ColorDistance(const sf::Color& a, const sf::Color& b)
{
    const float dr = (float)a.r - (float)b.r;
    const float dg = (float)a.g - (float)b.g;
    const float db = (float)a.b - (float)b.b;
    return dr * dr + dg * dg + db * db;
}

// Индекс центроида, ближайшего к цвету.
int FindNearestCentroid(const sf::Color& color, const std::vector<sf::Color>& centroids)
{
    float best = std::numeric_limits<float>::max();
    int bestIdx = 0;
    for (size_t j = 0; j < centroids.size(); ++j)
    {
        const float d = ColorDistance(color, centroids[j]);
        if (d < best) { best = d; bestIdx = (int)j; }
    }
    return bestIdx;
}

sf::Image KMeansQuantization(sf::Image& image, int k, int iterations = 15)
{
    const sf::Vector2u size = image.getSize();
    const size_t pixelCount = (size_t)size.x * size.y;
    if (pixelCount == 0) return image;

    // Выгружаем все пиксели в вектор sf::Color
    std::vector<sf::Color> pixels;
    pixels.reserve(pixelCount);
    for (unsigned y = 0; y < size.y; ++y)
        for (unsigned x = 0; x < size.x; ++x)
            pixels.push_back(image.getPixel({x, y}));

    // Случайная инициализация центроидов
    std::mt19937 rng;
    std::uniform_int_distribution<size_t> dist(0, pixelCount - 1);
    std::vector<sf::Color> centroids(k);
    for (int j = 0; j < k; ++j)
        centroids[j] = pixels[dist(rng)];

    // 
    std::vector<std::uint8_t> assignments(pixelCount, 0);
    // Итерации k-means
    for (int iter = 0; iter < iterations; ++iter)
    {
        // Каждый пиксель — к ближайшему центроиду.
        for (size_t i = 0; i < pixelCount; ++i)
            assignments[i] = (std::uint8_t)FindNearestCentroid(pixels[i], centroids);
        // Вектора для суммы цветов кластеров по каналам
        std::vector<double> sumR(k, 0.0), sumG(k, 0.0), sumB(k, 0.0);
        // Вектор для счета количества цветов к кластерах
        std::vector<int> counts(k, 0);
        // Складываем каналы цветов в свои кластеры и ведем счетчик пикселей в кластерах
        for (size_t i = 0; i < pixelCount; ++i)
        {
            const int c = assignments[i];
            sumR[c] += pixels[i].r;
            sumG[c] += pixels[i].g;
            sumB[c] += pixels[i].b;
            counts[c]++;
        }
        // Центроид - средний цвет
        for (int j = 0; j < k; ++j)
        {
            if (counts[j] > 0)
            {
                centroids[j] = sf::Color(
                    (std::uint8_t)std::round(sumR[j] / counts[j]),
                    (std::uint8_t)std::round(sumG[j] / counts[j]),
                    (std::uint8_t)std::round(sumB[j] / counts[j]));
            }
        }
    }

    // Финальное изображение
    sf::Image result(size);
    size_t i = 0;
    for (unsigned y = 0; y < size.y; ++y)
        for (unsigned x = 0; x < size.x; ++x, ++i)
            result.setPixel({x, y}, centroids[FindNearestCentroid(pixels[i], centroids)]);

    return result;
}


int main()
{
    sf::Image image;
    if(!image.loadFromFile("image.jpg"))
    {
		std::cout << "Failed to load image" << std::endl;
		return 1;
	}
    sf::Image original = image;
    int kValue = 10;
    int kIterations = 15;

    sf::RenderWindow window(sf::VideoMode({1024, 1024}), "AI4");
    window.setFramerateLimit(60);
    ImGui::SFML::Init(window);
 
    sf::Clock deltaClock;
    sf::Texture texture(sf::Vector2u(image.getSize().x, image.getSize().y));
    texture.update(image);
    sf::Sprite sprite(texture);
    bool imageChanged = false;

    while (window.isOpen())
    {
        sf::Time time = deltaClock.getElapsedTime();
        deltaClock.restart();

        while (const std::optional event = window.pollEvent())
        {
            ImGui::SFML::ProcessEvent(window, *event);
            if (event->is<sf::Event::Closed>())
            {
                window.close();
            }
        }
        ImGui::SFML::Update(window, time);

        ImGui::SetNextWindowPos(ImGui::GetMainViewport()->GetCenter(), ImGuiCond_Appearing, ImVec2(0.5f, -1.5f));
        ImGui::SetNextWindowSize(ImVec2(1000, 205));

        ImGui::Begin(u8"k-means", NULL, ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoCollapse);

        ImGui::SliderInt(u8"Number of clusters (K)", &kValue, 1, 100);
        ImGui::SliderInt(u8"Iterations", &kIterations, 1, 50);

        if (ImGui::Button(u8"Apply k-means"))
        {
            image = KMeansQuantization(image, kValue, kIterations);
            imageChanged = true;
        }
        ImGui::SameLine();
        if (ImGui::Button(u8"Restore image")) { image = original; imageChanged = true; }

        // Histogram
        float histogram[256] = { 0 };
        for (unsigned x = 0; x < image.getSize().x; ++x)
            for (unsigned y = 0; y < image.getSize().y; ++y)
            {
                sf::Color p = image.getPixel(sf::Vector2u(x, y));
                float br = 0.299f * p.r + 0.587f * p.g + 0.114f * p.b;
                histogram[(int)br]++;
            }
        float maxH = 0;
        for (int i = 0; i < 256; i++) if (maxH < histogram[i]) maxH = histogram[i];
        ImGui::PlotHistogram("##values", histogram, IM_ARRAYSIZE(histogram), 0, NULL, 0.f, maxH, ImVec2(985, 100));

        ImGui::End();

        if (imageChanged)
        {
            texture.update(image);
            imageChanged = false;
        }

        window.clear(sf::Color::Black);
        window.draw(sprite);
        ImGui::SFML::Render(window);
        window.display();
    }
    ImGui::SFML::Shutdown();
    return 0;
}
