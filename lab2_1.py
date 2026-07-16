# ===============================
# LAB TASK 1 – COMPLETE
# ===============================
# 1️⃣ (i) Create an instance of a class and display namespace
print("\n--- Task 1 (i): Instance + Namespace ---")
class TestClass:
    pass
obj = TestClass()
print("Namespace of obj:", obj.__dict__)
# 2️⃣ (ii) student_data() function
print("\n--- Task 1 (ii): student_data() function ---")
def student_data(student_id, student_name=None, student_class=None):
    print("ID:", student_id)
    if student_name:
        print("Name:", student_name)
    if student_class:
        print("Class:", student_class)
student_data(101, "Ali", "BSCS")
# 3️⃣ (iii) Simple Student class, display type, dict, module
print("\n--- Task 1 (iii): Class type, dict, module ---")
class Student:
    pass
print("Type:", type(Student))
print("Dict keys & values:", Student.__dict__)
print("Module:", Student.__module__)
# 4️⃣ (iv) Two empty classes, instance and subclass check
print("\n--- Task 1 (iv): Empty classes + checks ---")
class StudentEmpty:
    pass
class MarksEmpty:
    pass
s = StudentEmpty()
m = MarksEmpty()
print("Is s instance of StudentEmpty?", isinstance(s, StudentEmpty))
print("Is m instance of MarksEmpty?", isinstance(m, MarksEmpty))
print("Is StudentEmpty subclass of object?", issubclass(StudentEmpty, object))
print("Is MarksEmpty subclass of object?", issubclass(MarksEmpty, object))
# 5️⃣ (v) Modify attributes
print("\n--- Task 1 (v): Modify attributes ---")
class StudentMod:
    def __init__(self, name, marks):
        self.student_name = name
        self.marks = marks
student1 = StudentMod("Ali", 80)
print("Original:", student1.student_name, student1.marks)
student1.student_name = "Ahmed"
student1.marks = 90
print("Modified:", student1.student_name, student1.marks)
# 6️⃣ (vi) Add & remove attribute
print("\n--- Task 1 (vi): Add & Remove attribute ---")
class StudentAttr:
    student_id = 1
    student_name = "Ali"
# Add attribute
StudentAttr.student_class = "BSCS"
print("After adding student_class:", StudentAttr.__dict__)
# Remove attribute
del StudentAttr.student_name
print("After removing student_name:", StudentAttr.__dict__)
# 7️⃣ (vii) Display attributes via function
print("\n--- Task 1 (vii): Function to display attributes ---")
class StudentFunc:
    student_id = 1
    student_name = "Ali"
    student_class = "BSCS"
    def display(self):
        print("Attributes & values:", self.__dict__)
s2 = StudentFunc()
s2.display()
# 8️⃣ (viii) Two instances with assigned values
print("\n--- Task 1 (viii): Two instances ---")
class StudentInstances:
    pass
student1 = StudentInstances()
student2 = StudentInstances()
student1.name = "Ali"
student1.marks = 80
student2.name = "Sara"
student2.marks = 90
print("Student1:", student1.__dict__)
print("Student2:", student2.__dict__)
# 9️⃣ (ix) Memory allocation test
print("\n--- Task 1 (ix): Memory allocation ---")
import sys
class StudentMemory:
    pass
s_mem = StudentMemory()
print("Memory size of s_mem:", sys.getsizeof(s_mem), "bytes")
# 🔟 (x) Reduce memory using __slots__
print("\n--- Task 1 (x): Reduce memory with __slots__ ---")
class StudentSlots:
    __slots__ = ['name', 'marks']
    def __init__(self, name, marks):
        self.name = name
        self.marks = marks
s_slot = StudentSlots("Ali", 80)
print("StudentSlots attributes:", s_slot.name, s_slot.marks)
print("Memory size of s_slot:", sys.getsizeof(s_slot), "bytes")