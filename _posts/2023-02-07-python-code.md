---
layout: post
title: "How to write clean Python code"
date: 2024-11-12 15:09:00
last_updated: 2026-10-31
permalink: /blog/2023/python-code/
description: "Naming, comments, modules, tests, docstrings, exceptions and keyword arguments: the basic habits that keep Python code readable and easy to change"
tags: [python, coding]
categories: [code]
featured: false
---

Python is a lovely language, and it is very easy to write a mess in it.

The interpreter doesn't care whether you called a variable `w`, or whether a function has a single word of explanation. The person who opens this code in six months will care, and most often that person is you. Here are nine habits that will help them. The examples are tiny on purpose.

## Meaningful names
{: id="-use-meaningful-naming-conventions"}

These names tell you nothing:

```python
x = 5
y = 10
z = x + y
w = z * 2
```

The code computes the right answer. What exactly it computes is known only to the author, and not for long. Here are the same variables with proper names:

```python
first_number = 5
second_number = 10
sum_of_numbers = first_number + second_number
double_sum = sum_of_numbers * 2
```

Code is also hard to read when it is cramped. The PEP 8 style guide says where indentation, spaces and blank lines should go, and it is easier to accept it once than to argue about every space. Here is some code with everything piled together:

```python
def calc_sum(a, b, c, d):
    return a + b + c + d
def calc_diff(a, b, c, d):
    return a - b - c - d
def calc_product(a, b, c, d):
    return a * b * c * d
def calc_quotient(a, b, c, d):
    return a / b / c / d
def process_data(a, b, c, d):
    s = calc_sum(a, b, c, d)
    diff = calc_diff(a, b, c, d)
    p = calc_product(a, b, c, d)
    q = calc_quotient(a, b, c, d)
    print("Sum: ", s)
    print("Difference: ", diff)
    print("Product: ", p)
    print("Quotient: ", q)
```

And the same code, tidied up. I never got round to the names `s`, `p` and `q`, so those are yours to fix:

```python
def calc_sum(a, b, c, d):
    return a + b + c + d

def calc_diff(a, b, c, d):
    return a - b - c - d

def calc_product(a, b, c, d):
    return a * b * c * d

def calc_quotient(a, b, c, d):
    return a / b / c / d

def process_data(a, b, c, d):
    s = calc_sum(a, b, c, d)
    diff = calc_diff(a, b, c, d)
    p = calc_product(a, b, c, d)
    q = calc_quotient(a, b, c, d)
    
    results = {
        "Sum": s,
        "Difference": diff,
        "Product": p,
        "Quotient": q
    }
    
    return results
```

There are blank lines between the functions now (PEP 8 even asks for two). And `process_data` no longer prints anything: it returns a dictionary, so you can show the results, save them or check them in a test.

## Useful comments
{: id="-write-comments"}

A comment belongs in a difficult place, to explain why the code is there and why it is written this way. First, an unfortunate example:

```python
def calc_sum(a, b):
    # function to calculate sum
    c = a + b
    return c

# this function calculates sum of two numbers
def calc_difference(a, b):
    return a - b
```

The first comment states the obvious. The second would at best repeat the function's name, and it is wrong: it announces a sum where the code subtracts. This is better:

```python
def calc_sum(a, b):
    """
    This function calculates the sum of two numbers `a` and `b`.
    The function takes in two arguments, `a` and `b`, and returns their sum.
    """
    return a + b

def calc_difference(a, b):
    """
    This function calculates the difference between two numbers `a` and `b`.
    The function takes in two arguments, `a` and `b`, and returns the difference of `a` and `b`.
    """
    return a - b
```

The description has moved inside the function, where it is called a *docstring*, and everything in it is true. It says what the function does, what arguments it takes and what it returns. For adding two numbers this is probably too much; in a longer function it will save somebody time.

Leave the comments inside the code for what neither the name nor the docstring can say: why it is done this way.

## Modules and packages
{: id="-use-modules-and-packages"}

Before writing something yourself, look in the Python Standard Library: the module you need may already be there. Arrange your own code so that everything about one task lives in one place.

Take an application that shows the current temperature and conditions in a given city. The project can be laid out like this:

```
weather_app/
    __init__.py
    weather.py
    utils/
        __init__.py
        api.py
        data_processing.py
```

The user works with the main module, `weather.py`. It has a single function, which reports the weather (the lines that import `utils` are left out):

```python
def get_current_weather(city: str) -> dict:
    """
    Gets the current weather information for the given city.

    Args:
        city (str): The city for which to get the weather information.

    Returns:
        dict: The weather information for the given city.
    """
    weather_data = utils.api.get_weather_data(city)
    processed_data = utils.data_processing.process_weather_data(weather_data)

    return processed_data
```

The `utils` package holds two modules with helper functions. `api.py` fetches the raw weather data from an API, and `data_processing.py` turns it into something readable. Both may come in handy in other projects, which is why they live separately:

```python
# api.py
def get_weather_data(city: str) -> dict:
    """
    Retrieves the raw weather data for the given city.

    Args:
        city (str): The city for which to retrieve the weather data.

    Returns:
        dict: The raw weather data for the given city.
    """
    # code to retrieve data from API
    return raw_data

# data_processing.py
def process_weather_data(raw_data: dict) -> dict:
    """
    Processes the raw weather data into a more readable format.

    Args:
        raw_data (dict): The raw weather data.

    Returns:
        dict: The processed weather data.
    """
    # code to process data
    return processed_data
```

## Tests
{: id="-test-your-code"}

A test runs your code and compares the answer with the one you expected. It is also a kind of documentation, because it shows how to call a function and what comes back.

Take a module `calculator.py`, a simple calculator, and write one test per operation with the `unittest` library:

```python
import unittest
import calculator

class TestCalculator(unittest.TestCase):
    def test_addition(self):
        result = calculator.add(2, 3)
        self.assertEqual(result, 5)

    def test_subtraction(self):
        result = calculator.subtract(5, 3)
        self.assertEqual(result, 2)

    def test_multiplication(self):
        result = calculator.multiply(2, 3)
        self.assertEqual(result, 6)

    def test_division(self):
        result = calculator.divide(6, 2)
        self.assertEqual(result, 3)

if __name__ == '__main__':
    unittest.main()
```

`assertEqual` compares the result with the expected one, and if they differ, the test fails. In a real project, test the edge cases and the errors too. This one is asking for a test of division by zero.

If a test fails and you can't see why, print the intermediate values with `print`, or take a debugger such as `pdb`. The program will stop at the line with `set_trace` and wait while you look at the variables (`p result`) and step to the next line (`n`):

```python
import calculator
import pdb

result = calculator.add(2, 3)
pdb.set_trace() # Set a breakpoint
print(result)
```

## Documentation in plain words
{: id="-document-your-code"}

Classes have docstrings too. A class says what it is for and what attributes it has, and each of its methods gets a docstring of its own. Write them the way you would explain the code to a colleague:

```python
class Circle:
    """
    Class to represent a circle with a given radius.

    Attributes:
        radius (float): The radius of the circle.
    """

    def __init__(self, radius: float):
        """
        Initializes the Circle class with a given radius.

        Args:
            radius (float): The radius of the circle.
        """
        self.radius = radius

    def area(self) -> float:
        """
        Calculates the area of the circle.

        Returns:
            float: The area of the circle.
        """
        return 3.14 * (self.radius ** 2)

    def circumference(self) -> float:
        """
        Calculates the circumference of the circle.

        Returns:
            float: The circumference of the circle.
        """
        return 2 * 3.14 * self.radius
```

Mention what the code can't do as well. This one, for example, ought to admit that it rounds π to 3.14.

## Exceptions
{: id="-handle-exceptions-gracefully"}

A file is missing, the network is down, the user typed a zero. If the program has to carry on after that, the exception must be caught, and Python has `try` and `except` for this:

```python
try:
    # code that may raise an exception
    result = 10 / 0
except ZeroDivisionError as error:
    # handle the exception
    print("An error occurred:", error)
    print("Please provide a non-zero value for division")
```

The code in the `try` block divides by zero and raises a `ZeroDivisionError`. The `except` block catches it and tells the user what went wrong and how to fix it, and the program keeps running.

There can be several such blocks:

```python
try:
    # code that may raise an exception
    with open("file.txt") as file:
        data = file.read()
except FileNotFoundError as error:
    # handle the exception
    print("An error occurred:", error)
    print("Please provide a valid file path")
except Exception as error:
    # handle any other exceptions
    print("An unexpected error occurred:", error)
```

The first `except` deals with the missing file and says what to correct. The second catches everything else and prints a general message. The order matters: Python takes the first block that fits, so the specific case goes before the general one.

## Keyword arguments
{: id="-use-keyword-arguments"}

A function's arguments can have default values, and the caller can pass them by name:

```python
def greet(name, message="Hello"):
    print(f"{message}, {name}!")

greet("John") # Output: Hello, John!
greet("Jane", message="Hi") # Output: Hi, Jane!
```

In `greet("John")` there is no greeting, so the function uses the default, `"Hello"`. In `greet("Jane", message="Hi")` the greeting is passed by name, and you can see at once what `"Hi"` is for. The more arguments a function has, the more this helps.

## The Zen of Python
{: id="️-follow-the-zen-of-python"}

Type `import this`, and Python prints its own Zen, a set of short rules for writing good code in it. I put some of them into the comments below. The advice on names is mine: the Zen never mentions them, though it does say that readability counts.

```python
import this

def sort_data(data):
    # Simple is better than complex
    data.sort()
    return data

# Readability counts
def add(a, b):
    # Explicit is better than implicit
    return a + b

# Flat is better than nested
def flatten(lists):
    result = []
    for sublist in lists:
        for item in sublist:
            result.append(item)
    return result

# Use meaningful names
def calculate_average_score(scores):
    total = 0
    count = 0
    for score in scores:
        total += score
        count += 1
    # One obvious way to do it
    return total / count
```

`sort_data` is simple because the built-in `sort` does all the work. Just remember that it changes the list you pass in; if you still need the old order, use `sorted`.

`flatten` turns a list of lists into one flat list, which is easier to work with. And `calculate_average_score` tells you what it returns before you look inside, which `calc` would not.

## Refactoring
{: id="-refactor-your-code-regularly"}

Refactoring improves the code on the inside while it behaves the same on the outside. Complicated parts get simpler, and whatever is redundant or repeated goes:

```python
# Original code
def calculate_sum(numbers):
    result = 0
    for number in numbers:
        result += number
    return result

# Refactored code
def calculate_sum(numbers):
    return sum(numbers)
```

`calculate_sum` used to go through the numbers and add them up itself, and now the built-in `sum` does it. The code is shorter and faster. Whether the result is still exactly the same is a question for the tests.
