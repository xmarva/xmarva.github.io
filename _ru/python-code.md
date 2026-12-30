---
layout: post
lang: ru
permalink: /ru/blog/2023/python-code/
title: "Как писать чистый код на Python"
date: 2024-11-12 15:09:00
last_updated: 2026-10-31
description: "Имена, комментарии, модули, тесты, docstring, исключения и именованные аргументы. Простые привычки, с которыми собственный код можно прочесть и через полгода"
tags: [python, coding]
categories: [code]
featured: false
---
{% raw %}

До чего же хорош Python, и до чего же легко писать на нём как попало!

Интерпретатор стерпит и переменную `w`, и функцию без единого пояснения. Труднее придётся человеку, который откроет этот код через полгода, а чаще всего это вы сами. Ниже девять привычек, которые его выручат. Примеры нарочно крошечные.

## Имена, которые говорят за себя
{: id="-use-meaningful-naming-conventions"}

Вот имена, по которым не догадаешься ни о чём:

```python
x = 5
y = 10
z = x + y
w = z * 2
```

Считает этот код верно. Что именно он считает, знает один автор, и то недолго. А вот те же переменные, но представленные как следует:

```python
first_number = 5
second_number = 10
sum_of_numbers = first_number + second_number
double_sum = sum_of_numbers * 2
```

Ещё код портит теснота. Как расставлять отступы, пробелы и пустые строки, написано в руководстве по стилю PEP 8, и проще один раз его принять, чем спорить о каждом пробеле. Вот код, где всё свалено в одну кучу:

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

Тот же код после уборки. До имён `s`, `p` и `q` она не дошла, исправьте их сами:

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

Между функциями появились пустые строки (PEP 8 просит даже по две). А `process_data` больше ничего не печатает и возвращает словарь, так что с результатами теперь можно делать что угодно: вывести на экран, сохранить, проверить тестом.

## Комментарии для тех, кто придёт после вас
{: id="-write-comments"}

Комментарий нужен в сложном месте, чтобы объяснить, зачем этот код написан и почему именно так. Сначала неудачный пример:

```python
def calc_sum(a, b):
    # function to calculate sum
    c = a + b
    return c

# this function calculates sum of two numbers
def calc_difference(a, b):
    return a - b
```

Первый комментарий сообщает очевидное. Второй и без ошибки лишь повторял бы имя функции, а он ещё и врёт: обещает сумму, хотя функция вычитает. Вот как надо:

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

Описание переехало внутрь функции и теперь говорит правду. Называется оно docstring, по-русски «строка документации». Из него видно, что функция делает, какие аргументы принимает и что возвращает. Для сложения двух чисел это, пожалуй, роскошь, а в функции подлиннее сбережёт чужое время. Комментарию внутри кода остаётся то, чего ни имя, ни docstring не скажут: почему сделано именно так.

## Каждому делу свой модуль
{: id="-use-modules-and-packages"}

Прежде чем писать своё, загляните в стандартную библиотеку Python: возможно, нужный модуль там уже есть. А свой код разложите так, чтобы всё, что относится к одному делу, лежало в одном месте.

Возьмём приложение, которое показывает температуру и погоду в выбранном городе. Проект можно устроить так:

```
weather_app/
    __init__.py
    weather.py
    utils/
        __init__.py
        api.py
        data_processing.py
```

Пользователь имеет дело с главным модулем, `weather.py`. Функция в нём одна-единственная, она и сообщает о погоде (строки с импортом в примере опущены):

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

В пакете `utils` два модуля со вспомогательными функциями. Один, `api.py`, добывает через API необработанные данные о погоде, другой, `data_processing.py`, приводит их к удобочитаемому виду. Оба могут пригодиться и в других проектах, поэтому живут отдельно:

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

## Тесты вместо надежды
{: id="-test-your-code"}

Тест запускает ваш код и сверяет ответ с тем, которого вы ждали. Заодно он служит документацией: по нему видно, как функцию вызывать и что она вернёт.

Возьмём модуль `calculator.py`, простой калькулятор, и напишем по тесту на каждое действие с помощью библиотеки `unittest`:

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

Метод `assertEqual` сравнивает результат с ожидаемым, и если они разошлись, тест считается проваленным. В настоящем проекте проверьте ещё крайние значения и ошибки. Здесь, например, так и просится тест на деление на ноль.

Когда тест провалился, а почему, непонятно, промежуточные значения можно вывести функцией `print`. А можно взять отладчик, например `pdb`. На строке с `set_trace` программа остановится и подождёт, пока вы посмотрите, чему равны переменные (`p result`), и выполните следующую строку (`n`):

```python
import calculator
import pdb

result = calculator.add(2, 3)
pdb.set_trace() # Set a breakpoint
print(result)
```

## Документация человеческим языком
{: id="-document-your-code"}

Docstring бывает не только у функций. У класса он рассказывает, для чего класс нужен и какие у него атрибуты, а у каждого метода есть свой. Пишите, как объяснили бы коллеге:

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

Не забудьте и о том, чего код не умеет. Здесь, например, стоило бы признаться, что π округлено до 3,14.

## Исключения без паники
{: id="-handle-exceptions-gracefully"}

Файл не нашёлся, сеть пропала, пользователь ввёл ноль. Если программа должна это пережить, исключение нужно перехватить. Для этого в Python есть `try` и `except`:

```python
try:
    # code that may raise an exception
    result = 10 / 0
except ZeroDivisionError as error:
    # handle the exception
    print("An error occurred:", error)
    print("Please provide a non-zero value for division")
```

Код в блоке `try` делит на ноль и вызывает исключение `ZeroDivisionError`. Блок `except` его перехватывает и объясняет пользователю, что пошло не так и как это исправить. Программа работает дальше.

Перехватчиков может быть и несколько:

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

Первый `except` отвечает за ненайденный файл и подсказывает, что исправить. Второй ловит всё остальное и выводит общее сообщение. Порядок важен: Python берёт первый подходящий блок, поэтому частный случай стоит раньше общего.

## Аргументы по имени
{: id="-use-keyword-arguments"}

Аргументам функции можно задать значения по умолчанию, а при вызове называть их по имени:

```python
def greet(name, message="Hello"):
    print(f"{message}, {name}!")

greet("John") # Output: Hello, John!
greet("Jane", message="Hi") # Output: Hi, Jane!
```

В вызове `greet("John")` приветствия нет, и функция берёт `"Hello"`. В вызове `greet("Jane", message="Hi")` оно передано по имени, и сразу видно, что `"Hi"` это приветствие. Чем больше у функции аргументов, тем заметнее польза.

## Дзен Python
{: id="️-follow-the-zen-of-python"}

Наберите `import this`, и Python напечатает собственный дзен, свод коротких правил о том, как писать на нём хороший код. Несколько правил я вписала в комментарии к функциям, а совет о понятных именах добавила от себя:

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

Функция `sort_data` проста: всю работу делает встроенный метод `sort`. Учтите только, что он меняет сам переданный список. Если старый порядок ещё нужен, возьмите `sorted`. Функция `flatten` разворачивает список списков в один плоский, с которым легче обращаться. А по имени `calculate_average_score` понятно, что она вернёт, ещё до того, как заглянешь внутрь.

## Рефакторинг как привычка
{: id="-refactor-your-code-regularly"}

Рефакторингом называют переделку, после которой код внутри стал лучше, а снаружи ведёт себя по-прежнему. Распутывают сложные куски, выбрасывают лишнее и повторяющееся:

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

Раньше `calculate_sum` сама перебирала числа и складывала их, а теперь поручает это встроенной `sum`. Результат прежний, код короче и быстрее. А чтобы убедиться, что результат и правда прежний, пригодятся тесты.

{% endraw %}
