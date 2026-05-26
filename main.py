import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f" Используемое устройство: {device}")

# ==========================================
# 1. СЛОВАРЬ UNICODE И ТОКЕНИЗАТОР
# ==========================================

def generate_full_unicode_sample():
    codes = set()
    for i in range(0, 3000): codes.add(i)
    for i in range(0, 1000): codes.add(0x4E00 + i)
    for i in range(0x1F600, 0x1F64F): codes.add(i)
    return codes

unicode_codes = generate_full_unicode_sample()
all_chars = [chr(code) for code in sorted(unicode_codes)]

char_to_idx = {"[PAD]": 0}
for idx, char in enumerate(all_chars, start=1):
    char_to_idx[char] = idx

vocab_size = len(char_to_idx)
print(f"Успешно создан словарь! Всего символов (N): {vocab_size}")


def text_to_tensor(text, max_len=128):
    indices = [char_to_idx[c] for c in text if c in char_to_idx]
    indices = indices[:max_len]
    indices += [0] * (max_len - len(indices))
    return torch.tensor(indices, device=device)


# ==========================================
# 2. МОДЕЛЬ ЭМБЕДДИНГОВ БИГРАММ
# ==========================================

class CharBiGramEmbeddingModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim=64):
        super().__init__()
        self.char_embeddings = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        self.project_bigram = nn.Sequential(
            nn.Linear(embedding_dim * 2, embedding_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        self.fc = nn.Linear(embedding_dim, embedding_dim)

    def forward_once(self, x):
        chars_emb = self.char_embeddings(x)
        
        left_chars = chars_emb[:, :-1, :]  
        right_chars = chars_emb[:, 1:, :]   
        
        bigrams_emb = torch.cat([left_chars, right_chars], dim=-1)
        bigrams_flat = self.project_bigram(bigrams_emb)
        
        text_features = bigrams_flat.mean(dim=1)
        output = self.fc(text_features)
        return F.normalize(output, p=2, dim=1)

    def forward(self, task_tensor, category_tensor):
        emb_task = self.forward_once(task_tensor)
        emb_cat = self.forward_once(category_tensor)
        return emb_task, emb_cat


# ==========================================
# 3. ДАТАСЕТ ДЛЯ ОБУЧЕНИЯ
# ==========================================

train_data = [
    ("Купить абонемент в тренажерный зал", "Здоровье и спорт"),
    ("Сходить на пробежку вечером", "Здоровье и спорт"),
    ("Записаться на прием к стоматологу", "Здоровье и спорт"),
    
    ("Подготовить презентацию для созвона", "Карьера и бизнес"),
    ("Ответить на рабочие письма в почте", "Карьера и бизнес"),
    ("Написать ТЗ для разработчиков", "Карьера и бизнес"),

    ("Прочитать 20 страниц книги по Python", "Саморазвитие и учеба"),
    ("Посмотреть лекцию про нейросети", "Саморазвитие и учеба"),
    ("Изучить основы тригонометрии", "Саморазвитие и учеба"),

    ("Поиграть в приставку на выходных", "Отдых и развлечения"),
    ("Посмотреть новый фильм в кинотеатре", "Отдых и развлечения"),
    ("Встретиться с друзьями в баре", "Отдых и развлечения"),
]

wheel_categories = [
    "Здоровье и спорт",
    "Карьера и бизнес",
    "Саморазвитие и учеба",
    "Отдых и развлечения"
]

train_tasks = torch.stack([text_to_tensor(item[0]) for item in train_data])
train_cats = torch.stack([text_to_tensor(item[1]) for item in train_data])


# ==========================================
# 4. ЦИКЛ ОБУЧЕНИЯ (Multi-Label BCE Loss)
# ==========================================

model = CharBiGramEmbeddingModel(vocab_size=vocab_size, embedding_dim=64).to(device)
optimizer = optim.AdamW(model.parameters(), lr=0.005, weight_decay=0.01)
criterion = nn.BCEWithLogitsLoss()

print("\n Начинаем точечное обучение Dual-Encoder модели...")
model.train()

# Строим точную матрицу совпадений (маска пересечений)
# Если категория i-й задачи совпадает с категорией j-й задачи, ставим 1, иначе 0
targets = torch.zeros(len(train_data), len(train_data), device=device)
for i in range(len(train_data)):
    for j in range(len(train_data)):
        if train_data[i][1] == train_data[j][1]:
            targets[i][j] = 1.0

for epoch in range(1, 151):
    optimizer.zero_grad()
    
    emb_tasks, emb_cats = model(train_tasks, train_cats)
    
    # Считаем схожесть пар
    similarity_matrix = torch.mm(emb_tasks, emb_cats.t())
    
    # Масштабируем и сдвигаем logits для BCE лосса
    logits = similarity_matrix * 10.0 - 5.0
    
    loss = criterion(logits, targets)
    loss.backward()
    optimizer.step()
    
    if epoch % 30 == 0 or epoch == 1:
        print(f"Эпоха {epoch:3d}/150 | Loss: {loss.item():.4f}")

print("\n Обучение завершено успешно!")


# ==========================================
# 5. ТЕСТИРОВАНИЕ ONE-SHOT СПОСОБНОСТЕЙ
# ==========================================
model.eval()

test_todos = [
    "Поприседать со штангой в зале",          
    "Дописать код микросервиса для работы",   
    "Слушать курс по истории онлайн"          
]

print("\n=== Проверка One-Shot работы модели на новых задачах ===")

with torch.no_grad():
    for todo in test_todos:
        todo_tensor = text_to_tensor(todo).unsqueeze(0)
        task_emb = model.forward_once(todo_tensor)
        
        best_cat = None
        best_score = -2.0 
        
        for cat in wheel_categories:
            cat_tensor = text_to_tensor(cat).unsqueeze(0)
            cat_emb = model.forward_once(cat_tensor)
            
            similarity = torch.mm(task_emb, cat_emb.t()).item()
            
            if similarity > best_score:
                best_score = similarity
                best_cat = cat
                
        print(f"Задача: '{todo}'")
        print(f"👉 Категория: '{best_cat}' (Сходство: {best_score:.4f})\n")
