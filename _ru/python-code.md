---
layout: post
lang: ru
permalink: /ru/blog/2023/python-code/
title: "Как писать чистый код на Python"
date: 2024-11-12 15:09:00
last_updated: 2026-10-31
description: "Внятные имена, модули, тесты, docstring, исключения и именованные аргументы. Простые привычки, за которые вы сами скажете себе спасибо через полгода"
tags: [python, coding]
categories: [code]
featured: false
---
{% raw %}

До чего же хорош Python, и до чего же легко писать на нём как попало!

На нём делают сайты, изучают данные и учат машины учиться.

Пишете вы на нём давно или только начинаете, код должен быть надёжным, легко читаться и не превращать каждую правку в мучение.

Разберём основные правила хорошего кода на Python, а к ним прибавим несколько советов, с которыми ваши программы станут ещё лучше.

## Имена, которые говорят за себя
{: id="-use-meaningful-naming-conventions"}

Хороший код на Python узнаётся не в последнюю очередь по именам: прочёл имя и понял, что за ним стоит.

Назовите переменные, функции и классы коротко и по существу, и код станет легче и читать, и понимать.

Если к тому же держаться общих правил, имена реже сталкиваются друг с другом, ошибок выходит меньше, а сопровождать программу проще.

Вот имена, по которым не догадаешься ни о чём:

```python
x = 5
y = 10
z = x + y
w = z * 2
```

А вот те же переменные, но представленные как следует:

```python
first_number = 5
second_number = 10
sum_of_numbers = first_number + second_number
double_sum = sum_of_numbers * 2
```

Одними именами дело не ограничивается. Нужны ещё правильные отступы, пробелы и переносы строк, и нужно руководство по стилю, которого вы держитесь, например PEP 8.

Ясный, аккуратно разложенный код проще понять и изменить, и ошибок в нём заводится меньше.

Вот код, где всё свалено в одну кучу:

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
    d = calc_diff(a, b, c, d)
    p = calc_product(a, b, c, d)
    q = calc_quotient(a, b, c, d)
    print("Sum: ", s)
    print("Difference: ", d)
    print("Product: ", p)
    print("Quotient: ", q)
```

Тот же код после уборки:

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
    d = calc_diff(a, b, c, d)
    p = calc_product(a, b, c, d)
    q = calc_quotient(a, b, c, d)
    
    results = {
        "Sum": s,
        "Difference": d,
        "Product": p,
        "Quotient": q
    }
    
    return results
```

## Комментарии для тех, кто придёт после вас
{: id="-write-comments"}

Комментарий объясняет другим разработчикам, что делает код и почему он здесь оказался.

Комментируйте сложные места, рассказывайте, для чего код написан, и записывайте ход своих мыслей.

Эти записи пригодятся и вам самим, когда вы вернётесь к собственному коду спустя время и не сразу его узнаете. Сначала неудачный пример:

```python
def calc_sum(a, b):
    # function to calculate sum
    c = a + b
    return c

# this function calculates sum of two numbers
def calc_difference(a, b):
    return a - b
```

Толку от таких комментариев немного: зачем нужны функции, по ним не поймёшь.

Первый сообщает очевидное и ничего к нему не добавляет. Второй и без ошибки лишь повторял бы имя функции, а он ещё и врёт: обещает сумму, хотя функция вычитает. Вот как надо:

```python
def calc_sum(a, b):
    """
    This function calculates the sum of two numbers `a` and `b`.
    The function takes in two keyword arguments, `a` and `b`, and returns their sum.
    """
    # calculate the sum of `a` and `b`
    c = a + b
    return c

def calc_difference(a, b):
    """
    This function calculates the difference between two numbers `a` and `b`.
    The function takes in two keyword arguments, `a` and `b`, and returns the difference of `a` and `b`.
    """
    # calculate the difference between `a` and `b`
    return a - b
```

Эти комментарии ясно и коротко объясняют, для чего нужна каждая функция и как она себя ведёт.

Описание в начале функции называют docstring, по-русски «строка документации». По нему сразу видно, что функция делает и какие аргументы принимает, поэтому такой код проще и читать, и сопровождать.

## Каждому делу свой модуль
{: id="-use-modules-and-packages"}

Модули и пакеты делят код на части, которыми можно пользоваться снова и снова.

Всё, что относится к одному делу, лежит в одном месте, и с таким кодом легче управляться: понимать его, наводить в нём порядок, сопровождать.

Прежде чем писать своё, загляните в стандартную библиотеку Python, где множество модулей и пакетов уже готово. Импортируйте нужные в свою программу, и вы сбережёте время и силы.

Представьте простое приложение, которое показывает, какая сейчас в выбранном городе температура и погода. Проект можно устроить так:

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

В пакете `utils` живут два модуля со вспомогательными функциями: `api.py` добывает через API необработанные данные о погоде, а `data_processing.py` приводит их к удобочитаемому виду.

Оба модуля могут пригодиться и в других проектах, поэтому их удобно держать в отдельном пакете:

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
Тесты помогают ловить ошибки и убеждаться, что код работает так, как задумано.

Заодно они служат неплохой документацией, и по ним другим людям легче понять ваш код. Проверяйте все возможные случаи, в том числе крайние значения и ошибочные условия.

Возьмём модуль `calculator.py`, простой калькулятор с основными арифметическими действиями. С помощью библиотеки для тестов, например `unittest`, напишем по тесту на каждое действие:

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

Каждый тест отвечает за одно действие калькулятора: метод `assertEqual` сравнивает результат с тем, какого мы ждали.

Если результат другой, возникнет ошибка, и тест будет отмечен как проваленный.

Когда дойдёт до отладки, промежуточные результаты и значения переменных можно выводить функцией `print`. А можно взять отладчик, например `pdb`, пройти с ним программу шаг за шагом и посмотреть, чему равны переменные:

```python
import calculator
import pdb

result = calculator.add(2, 3)
pdb.set_trace() # Set a breakpoint
print(result)
```

## Документация человеческим языком
{: id="-document-your-code"}

Строки документации, те самые docstring, помогают другим понять, что делает код и как он работает.

Опишите в них код в общих чертах: для чего он нужен, как им пользоваться и чего он не умеет.

Пишите ясно и просто, как объяснили бы коллеге:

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

Из docstring класса видно, для чего класс нужен и какие у него атрибуты.

У каждого метода docstring свой. Там сказано, что метод делает, какие аргументы принимает и что возвращает.

Такой код легче понять и сопровождать, а другим проще им пользоваться и достраивать его под свои нужды.

## Исключения без паники
{: id="-handle-exceptions-gracefully"}

Непредвиденное рано или поздно случается, и если программа должна пережить его и работать дальше, без обработки исключений не обойтись.

Для этого в Python есть `try` и `except`. Позаботьтесь, чтобы сообщение об ошибке объясняло, что пошло не так и как это исправить:

```python
try:
    # code that may raise an exception
    result = 10 / 0
except ZeroDivisionError as error:
    # handle the exception
    print("An error occurred:", error)
    print("Please provide a non-zero value for division")
```

Код внутри блока `try` может вызвать исключение `ZeroDivisionError`, а в этом примере, где делят на ноль, вызовет его непременно.

Блок `except` перехватывает исключение и по-человечески объясняет пользователю, в чём дело.

Поэтому программа не обрывается, даже когда натыкается на неожиданную ошибку. Перехватчиков может быть и несколько:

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

Здесь код внутри блока `try` может вызвать `FileNotFoundError` или любое другое исключение.

Первый блок `except` отвечает за ненайденный файл и подсказывает пользователю, что исправить.

Второй блок `except` ловит все остальные исключения, какие могут возникнуть, и выводит общее сообщение об ошибке.

В обоих случаях программа продолжает работать, а пользователь узнаёт, что произошло.

## Аргументы по имени
{: id="-use-keyword-arguments"}

В Python можно задать аргументам функции значения по умолчанию, а при вызове называть аргументы по имени. Средство это сильное: код от него становится и понятнее, и гибче.

Заодно и строк в программе может стать меньше, а разобраться в ней проще:

```python
def greet(name, message="Hello"):
    print(f"{message}, {name}!")

greet("John") # Output: Hello, John!
greet("Jane", message="Hi") # Output: Hi, Jane!
```

Функция `greet` принимает два аргумента, `name` и `message`. Для приветствия `message` задано значение по умолчанию, `"Hello"`.

В вызове `greet("John")` приветствия нет, и функция берёт значение по умолчанию, `"Hello"`. В вызове `greet("Jane", message="Hi")` приветствие передано по имени, и программа печатает `"Hi, Jane!"`.

## Дзен Python
{: id="️-follow-the-zen-of-python"}

Дзеном Python называют собрание принципов и советов, как писать на этом языке хороший код.

Он учит писать просто, ясно и так, чтобы код было легко сопровождать, а когда решений несколько, подсказывает, какое выбрать.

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

Вот как мы следуем дзену Python в этом примере:

- пишем простой код, как в функции `sort_data`;
- даём переменным и функциям говорящие имена, например `calculate_average_score`;
- по возможности избавляемся от вложенности: функция `flatten` разворачивает список списков в один плоский;
- выражаемся явно и ничего не прячем, например отдаём результат через `return`.

## Рефакторинг как привычка
{: id="-refactor-your-code-regularly"}

Рефакторингом называют переделку, после которой код внутри стал лучше, а снаружи ведёт себя по-прежнему.

Она помогает найти слабые места, и со временем сопровождать код становится легче. Особенно важно это бывает в проектах, которые живут долго или требуют постоянных обновлений.

При рефакторинге распутывают сложные куски, ускоряют код и выбрасывают всё лишнее и повторяющееся. А ещё можно воспользоваться новыми возможностями и библиотеками, которых не было, когда вы писали первый вариант:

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

Раньше функция `calculate_sum` сама перебирала числа и складывала их, а теперь поручает это встроенной `sum`. Результат прежний, а код стал быстрее и понятнее: для этой работы в Python есть готовое средство.

{% endraw %}
