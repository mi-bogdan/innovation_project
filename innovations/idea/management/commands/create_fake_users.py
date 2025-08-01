from django.core.management.base import BaseCommand
from django.contrib.auth import get_user_model
from faker import Faker
import random

User = get_user_model()

class Command(BaseCommand):
    help = 'Создает заданное количество фейковых пользователей'

    def add_arguments(self, parser):
        parser.add_argument('total', type=int, help='Указывает количество создаваемых пользователей')

    def handle(self, *args, **kwargs):
        total = kwargs['total']
        fake = Faker()
        users_created = 0
        for _ in range(total):
            username = fake.unique.user_name()
            email = fake.unique.email()
            password = "1234"
            first_name = fake.first_name()
            last_name = fake.last_name()
            # Проверяем, существует ли пользователь с таким именем
            if not User.objects.filter(username=username).exists():
                user = User.objects.create_user(
                    username=username,
                    email=email,
                    password=password,
                    first_name=first_name,
                    last_name=last_name
                )
                users_created += 1
                self.stdout.write(self.style.SUCCESS(f'Пользователь {username} создан.'))
            else:
                self.stdout.write(self.style.WARNING(f'Пользователь с именем {username} уже существует.'))
        self.stdout.write(self.style.SUCCESS(f'Всего создано пользователей: {users_created}'))