from django.core.management.base import BaseCommand
from django.contrib.auth import get_user_model
from django.core.files.base import ContentFile
from django.db import transaction
import random
import io

from PIL import Image
import requests
from datasets import load_dataset

from idea.models import Pin, Board
from urllib.parse import unquote_plus

class Command(BaseCommand):
    help = 'Импортирует данные из датасета в модель Pin'

    def add_arguments(self, parser):
        parser.add_argument('--max_items', type=int, default=1000, help='Максимальное количество элементов для импорта')

    def handle(self, *args, **options):
        max_items = options['max_items']
        self.stdout.write(f'Начинаем импорт {max_items} элементов из датасета...')
        self.import_pins(max_items)

    def import_pins(self, max_items):
        # Получаем список пользователей и досок из базы данных
        User = get_user_model()
        users = list(User.objects.all())
        boards = list(Board.objects.all())

        if not users or not boards:
            self.stdout.write(self.style.ERROR('Необходимо иметь пользователей и доски в базе данных.'))
            return

        # Загружаем датасет с использованием streaming=True
        dataset = load_dataset("dalle-mini/YFCC100M_OpenAI_subset", streaming=True)

        # Получаем поток данных из датасета
        data_stream = dataset['train'].take(max_items)

        count = 0

        for item in data_stream:
            try:
                with transaction.atomic():
                    # Обрабатываем изображение
                    img_bytes = item.get('img', None)
                    if not img_bytes:
                        continue

                    image = Image.open(io.BytesIO(img_bytes))
                    image_format = image.format.lower()  # Определяем формат изображения (jpeg, png, и т.д.)

                    # Создаем файл из изображения
                    image_content = ContentFile(img_bytes)

                    # Генерируем имя файла
                    image_name = f'pin_{count}.{image_format}'

                    # Обрабатываем текстовые поля
                    title = item.get('title', '') or ''
                    description = item.get('description', '') or ''
                    usertags = item.get('usertags', '') or ''

                    # Нормализуем текстовые поля
                    title = unquote_plus(title)
                    description = unquote_plus(description)
                    usertags = unquote_plus(usertags)

                    # Ограничиваем длину полей и обрезаем пробелы
                    title = title.strip()[:250] if title else ''
                    description = description.strip() if description else ''
                    usertags = usertags.strip()[:255] if usertags else ''

                    # Пропускаем, если нет текстовой информации после нормализации
                    if not title and not description and not usertags:
                        continue

                    # Выбираем случайно пользователя и доску
                    user = random.choice(users)
                    board = random.choice(boards)

                    # Создаем объект Pin
                    pin = Pin(
                        title=title,
                        description=description,
                        user_tags=usertags,
                        user=user,
                        board=board,
                    )

                    pin.idea.save(image_name, image_content, save=False)

                    pin.save()  # Сохраняем объект, вызывая метод save(), который вычисляет embedding

                    count += 1

                    if count % 100 == 0:
                        self.stdout.write(f'{count} элементов импортировано.')

            except Exception as e:
                self.stdout.write(self.style.ERROR(f'Ошибка при обработке элемента: {e}'))
                continue  # Продолжаем с следующего элемента

        self.stdout.write(self.style.SUCCESS(f'Импорт завершен. Всего импортировано {count} элементов.'))