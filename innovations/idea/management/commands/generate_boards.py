# your_app/management/commands/generate_boards.py

from django.core.management.base import BaseCommand
from django.contrib.auth import get_user_model
from idea.models import Board  
from faker import Faker
import random

class Command(BaseCommand):
    help = 'Генерирует 300 досок и распределяет их среди существующих пользователей'

    def handle(self, *args, **options):
        fake = Faker()

        User = get_user_model()
        users = list(User.objects.all())

        if len(users) == 0:
            self.stdout.write(self.style.ERROR('В базе данных отсутствуют пользователи.'))
            return

        num_boards = 300  # Количество досок для создания
        num_users = len(users)

        self.stdout.write(f'Найдено {num_users} пользователей в системе.')
        self.stdout.write(f'Будет создано {num_boards} досок.')

        boards_created = 0

        for _ in range(num_boards):
            # Выбираем случайного пользователя из существующих
            user = random.choice(users)

            # Генерируем фейковые данные
            title = fake.sentence(nb_words=4)
            description = fake.paragraph(nb_sentences=3)

            # Создаем доску
            board = Board(
                title=title,
                description=description,
                user=user
            )
            board.save()
            boards_created += 1

            # Выводим прогресс
            if boards_created % 100 == 0:
                self.stdout.write(f'{boards_created} досок создано...')

        self.stdout.write(self.style.SUCCESS(f'Успешно создано {boards_created} досок.'))