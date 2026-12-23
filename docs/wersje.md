# Zasady wersji

Od wersji 1.0.0 gem stosuje [wersjonowanie semantyczne](https://semver.org/lang/pl/).

## Publiczne API

Należą do niego klasy i metody z modułów `TensorDict`, `Data`, `Envs`, `Modules`, `Objectives`, `Collectors`, `Trainers`
i `Record`: ich nazwy, argumenty, nazwy wpisów słownika i nazwy opcji.

Nie należą do niego:

- moduły `Ops`, `Keys` i `Workers` oraz wszystko, co jest prywatne,
- treść komunikatów błędów i wynik `inspect`,
- dokładne liczby losowe: to samo ziarno daje te same wyniki tylko w tej samej wersji gema i LibTorch,
- szybkość działania i pliki w katalogach `test` oraz `tools`.

## Co się zmienia w której wersji

| Wersja | Zmiany |
| --- | --- |
| 1.0.x | poprawki błędów |
| 1.x.0 | nowe klasy, metody i opcje; istniejący kod działa dalej |
| 2.0.0 | usunięcia i zmiany niezgodne wstecz |

- Nazwa przeznaczona do usunięcia działa co najmniej przez jedną wersję 1.x i wypisuje ostrzeżenie z nową nazwą.
- Wyjątkiem są błędy we wzorach: wynik zgodny z artykułem albo TorchRL jest poprawką, nawet jeśli zmienia uczenie.
  CHANGELOG opisuje każdą taką zmianę.
- Kopie uczenia i pliki `TensorDict` zapisane w 1.x wczyta każda późniejsza wersja 1.x.
- Obsługiwane wersje Ruby to 3.1, 3.2, 3.3, 3.4 i 4.0. Na każdej z nich CI uruchamia testy, a potem instaluje gem
  i sprawdza wszystkie tutoriale oraz skrócone przykłady.
- Zmiana najstarszej obsługiwanej wersji Ruby albo wymaganej wersji rbtorch_ai to co najmniej nowa wersja 1.x.0.
