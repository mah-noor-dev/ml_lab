
# 1️⃣ Trapezoid Class
class Trapezoid:
    def __init__(self, a, b, h):
        self.a = a      # base 1
        self.b = b      # base 2
        self.h = h      # height
    def area(self):
        return 0.5 * (self.a + self.b) * self.h
# 2️⃣ Parallelogram Class
class Parallelogram:
    def __init__(self, base, height):
        self.base = base
        self.height = height

    def area(self):
        return self.base * self.height
# 3️⃣ Create Objects with Example Values
t1 = Trapezoid(4, 6, 5)        # example dimensions
p1 = Parallelogram(5, 6)

# 4️⃣ Calculate Areas
area_trapezoid = t1.area()
area_parallelogram = p1.area()
print("Area of Trapezoid:", area_trapezoid)
print("Area of Parallelogram:", area_parallelogram)
# 5️⃣ Comparison Using Dictionary
areas = {
    "Trapezoid": area_trapezoid,
    "Parallelogram": area_parallelogram
}
# Find Largest Area
largest_shape = max(areas, key=areas.get)
print("\nAreas Dictionary:", areas)
print("Shape with Largest Area:", largest_shape)
# 6️⃣ Iterate for Different Dimensions
print("\n--- Testing Different Dimensions ---")
shapes_results = {}
# Example 1
t2 = Trapezoid(3, 5, 4)
p2 = Parallelogram(4, 5)
shapes_results["Test1_Trapezoid"] = t2.area()
shapes_results["Test1_Parallelogram"] = p2.area()
print("Results:", shapes_results)
print("Largest in Test1:", max(shapes_results, key=shapes_results.get))