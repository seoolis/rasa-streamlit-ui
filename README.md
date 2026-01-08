## Первый этап. Настройка окружений

В проекте используются два виртуальных окружения из-за несовместимости версий некоторых библиотек для Rasa и Streamlit.

1. Настройка окружения для Rasa:

>python -m pip install --upgrade pip setuptools wheel

>pip install --only-binary=psycopg2-binary psycopg2-binary

>pip install streamlit scikit-learn pandas

>pip install rasa==2.8.27

2. Запуск сервера Rasa производится командой:

>rasa run --enable-api --cors '*'   

3. Настройка окружения для Streamlit:

> python -m venv .venv-streamlit

>.venv-streamlit\Scripts\activate         

>pip install streamlit pandas scikit-learn   

>pip install PyYAML                         

4. Запуск веб-интерфейса Streamlit производится командой:

>streamlit run main.py

## Второй этап. Как обучить модель?

Для обучения модели нужно запустить сервер Rasa и веб-интерфейс Streamlit.

В веб-интерфейсе следует создать агента (чат-бот, бот), затем настроить его параметры - интенты и сущности.

После настройки параметров требуется нажать кнопку "Запустить обучение Rasa".

Дождавшись окончания обучения и увидев, что в директории проекта создалась папка models, в которой появился файл с расширением .tar.gz, нужно нажать CTRL + C в консолях с запущенными Rasa и Streamlit, а затем заново запустить их.

После этого моделью можно будет пользоваться.