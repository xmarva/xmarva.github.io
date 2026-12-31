---
layout: post
lang: es
permalink: /es/blog/2023/python-code/
title: "Cómo escribir código Python limpio"
date: 2024-11-12 15:09:00
last_updated: 2026-10-31
description: "Nombres, comentarios, módulos, pruebas y excepciones, pensando en quien leerá ese código dentro de seis meses, que probablemente será usted"
tags: [python, coding]
categories: [code]
featured: false
---
{% raw %}

¡Qué lenguaje tan agradecido es Python!

Con él se levantan sitios web, se exploran datos y se enseña a aprender a las máquinas.

Tanto si lleva años programando en él como si empezó la semana pasada, le conviene un código sólido, que se lea sin esfuerzo y se deje cambiar sin protestar.

En este artículo repaso las reglas básicas para escribirlo así y añado algunos consejos para que sus programas salgan todavía mejor.

## Nombres que dicen algo
{: id="-use-meaningful-naming-conventions"}

El buen código se nota, y mucho, en los nombres.

Cuando una variable, una función o una clase lleva un nombre breve que la describe, el programa se lee mejor y se entiende antes.

Ponerse de acuerdo en unas reglas evita además que dos cosas distintas acaben llamándose igual, ahorra errores y hace más llevadero el mantenimiento.

Con estos nombres no hay manera de saber de qué se está hablando:

```python
x = 5
y = 10
z = x + y
w = z * 2
```

La misma cuenta, con las variables ya presentadas:

```python
first_number = 5
second_number = 10
sum_of_numbers = first_number + second_number
double_sum = sum_of_numbers * 2
```

Con los nombres no basta. Hacen falta también sangrías correctas, espacios y saltos de línea en su sitio y una guía de estilo común, como PEP 8.

El código claro y ordenado es más fácil de entender y de modificar, y deja a los errores menos rincones donde esconderse.

Esto es lo que queda cuando del orden no se ocupa nadie:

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

Y esto, con aire entre las funciones y los resultados reunidos en un diccionario:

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

## Comentarios que ayudan
{: id="-write-comments"}

Un comentario les cuenta a otros desarrolladores qué hace el código y en qué contexto se escribió.

Sirve para aclarar un pasaje complicado, para anotar con qué fin está ahí cada cosa y para dejar constancia de cómo se llegó a esa solución.

También le servirá a usted cuando vuelva a su propio código al cabo de un tiempo y no acabe de reconocerlo. Primero, un ejemplo de cómo no hacerlo:

```python
def calc_sum(a, b):
    # function to calculate sum
    c = a + b
    return c

# this function calculates sum of two numbers
def calc_difference(a, b):
    return a - b
```

Estos comentarios describen poco y ayudan menos a entender para qué están las funciones.

El primero dice una obviedad. El segundo, en el mejor de los casos, repetiría el nombre de la función, y ni eso le sale bien, porque anuncia una suma donde el código resta. Hagámoslo de otra manera:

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

Ahora cada función explica, en pocas palabras y con claridad, para qué sirve y cómo se comporta.

El texto entre comillas triples que abre la función se llama *docstring*, cadena de documentación. Con leerlo ya se sabe qué hace la función y qué argumentos recibe, y mantener un código así cuesta menos.

## Módulos y paquetes
{: id="-use-modules-and-packages"}

Los módulos y los paquetes reparten el código en bloques que luego sirven para más de un programa.

Lo que trata de un mismo asunto queda junto, y así cuesta menos encontrarlo, entenderlo y mantenerlo.

Antes de escribir algo por su cuenta, mire en la biblioteca estándar de Python, donde hay muchos módulos y paquetes ya hechos. Basta con importarlos para ahorrarse tiempo y trabajo.

Supongamos que queremos una pequeña aplicación meteorológica que diga qué temperatura y qué tiempo hace ahora mismo en una ciudad. El proyecto se puede organizar así:

```
weather_app/
    __init__.py
    weather.py
    utils/
        __init__.py
        api.py
        data_processing.py
```

El usuario trata con el módulo principal, `weather.py`, que ofrece una sola función, la que informa del tiempo actual (en el ejemplo se han omitido las líneas que importan `utils`):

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

El paquete `utils` contiene dos módulos con funciones auxiliares. `api.py` pide a una API los datos meteorológicos en bruto y `data_processing.py` les da una forma más legible.

Como los dos pueden servir en otros proyectos, tiene sentido que vivan en un paquete aparte:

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

## Pruebas automáticas
{: id="-test-your-code"}
Las pruebas cazan errores y confirman que el código hace lo que se esperaba de él.

También son una buena documentación, porque quien las lee ve cómo se usa el código. Pruebe todas las situaciones posibles, incluidos los casos extremos y los que deben terminar en error.

Tomemos un módulo `calculator.py`, una calculadora sencilla con las operaciones aritméticas básicas. Con una biblioteca como `unittest` se puede escribir una prueba para cada operación:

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

Cada prueba se ocupa de una sola operación de la calculadora, y el método `assertEqual` comprueba que el resultado es el esperado.

Si no lo es, salta un error y la prueba aparece como fallida.

Para buscar el fallo se pueden mostrar con `print` los resultados intermedios y los valores de las variables. La alternativa es un depurador como `pdb`, que recorre el programa paso a paso y enseña por el camino cuánto vale cada variable:

```python
import calculator
import pdb

result = calculator.add(2, 3)
pdb.set_trace() # Set a breakpoint
print(result)
```

## Documentación en lenguaje humano
{: id="-document-your-code"}

Los docstrings están para que los demás entiendan qué hace el código y cómo funciona.

Tienen que contar, a grandes rasgos, para qué sirve, cómo se usa y hasta dónde llega.

Escríbalos con palabras claras y naturales, como se lo contaría a un colega:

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

El docstring de la clase dice qué representa y qué atributos tiene.

Cada método lleva el suyo, donde se cuenta qué hace, qué argumentos recibe y qué devuelve.

Un código así se entiende y se mantiene con menos trabajo, y a los demás les resulta más fácil usarlo y construir sobre él.

## Excepciones sin sobresaltos
{: id="-handle-exceptions-gracefully"}

Tarde o temprano ocurre algo inesperado. Si el programa tiene que seguir en marcha de todos modos, hay que ocuparse de las excepciones.

Para eso están `try` y `except`. Aproveche el mensaje de error para decir qué ha fallado y cómo se arregla:

```python
try:
    # code that may raise an exception
    result = 10 / 0
except ZeroDivisionError as error:
    # handle the exception
    print("An error occurred:", error)
    print("Please provide a non-zero value for division")
```

Dentro del bloque `try` hay una división entre cero, y Python responde con la excepción `ZeroDivisionError`.

El bloque `except` la atrapa y le explica al usuario qué ha pasado.

El programa, mientras tanto, sigue su camino. Abrir un archivo se presta a más sorpresas:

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

Aquí el bloque `try` puede tropezar con un `FileNotFoundError` o con cualquier otra excepción.

El primer `except` se encarga del archivo que no aparece y le indica al usuario qué corregir.

El segundo `except` recoge todo lo demás y da un mensaje genérico.

En ambos casos el programa continúa, y el usuario sabe a qué atenerse.

## Argumentos con nombre
{: id="-use-keyword-arguments"}

En Python un argumento puede traer un valor por defecto, y quien llama a la función puede referirse a él por su nombre. Con eso el código gana en claridad y en flexibilidad.

A veces, además, se ahorran líneas y se entiende mejor lo que queda:

```python
def greet(name, message="Hello"):
    print(f"{message}, {name}!")

greet("John") # Output: Hello, John!
greet("Jane", message="Hi") # Output: Hi, Jane!
```

La función `greet` recibe dos argumentos, `name` y `message`, y el segundo vale `"Hello"` mientras no se diga otra cosa.

En la llamada `greet("John")` se usa ese valor por defecto, `"Hello"`. En `greet("Jane", message="Hi")` manda el argumento con nombre, y en la pantalla aparece `"Hi, Jane!"`.

## El Zen de Python
{: id="️-follow-the-zen-of-python"}

El Zen de Python es una colección de principios sobre cómo se escribe buen código en este lenguaje.

Defiende el código sencillo, claro y fácil de mantener, y da consejos para elegir entre varias soluciones. Los comentarios del ejemplo lo citan, menos el de los nombres, que es un consejo mío:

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

Esos principios se notan en varios detalles del ejemplo:

- El código va directo al grano (la función `sort_data`).
- Las estructuras son planas siempre que se puede (`flatten` convierte una lista de listas en una sola).
- Todo se dice de forma explícita, sin sobrentendidos (los resultados se devuelven con `return`).

De los nombres el Zen no dice nada, pero sí dice que la legibilidad cuenta, y a eso ayuda un nombre como `calculate_average_score`.

## Refactorizar con regularidad
{: id="-refactor-your-code-regularly"}

Refactorizar es mejorar la estructura y la calidad del código sin que, visto desde fuera, haga nada distinto.

De paso se descubre qué partes piden un arreglo, y el programa sigue siendo manejable con los años. Se agradece sobre todo en los proyectos de vida larga y en los que hay que actualizar sin descanso.

Es la ocasión de simplificar lo enredado, acelerar lo lento y tirar lo que sobra. También la de aprovechar las funciones y las bibliotecas que han aparecido desde que se escribió la primera versión:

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

Antes `calculate_sum` recorría los números y los iba sumando uno a uno. Ahora le pasa el trabajo a `sum`, una función que Python ya trae y que hace la misma cuenta más deprisa y en una sola línea.

{% endraw %}
