# language: pl
Funkcja: Tutoriale średnio zaawansowane
  Czytelnik kopiuje kod ze strony, uruchamia go i dostaje te same wyniki.

  Szablon scenariusza: <tutorial>
    Zakładając że otwieram stronę z tutorialami po polsku
    Kiedy wybieram z listy tutorial "<tutorial>"
    I dopisuję kod każdego kroku do pliku i uruchamiam go, za każdym razem dostając wynik ze strony
    I dopisuję rozwiązanie ćwiczenia
    Wtedy program wypisuje na końcu "<wynik>"

    Przykłady:
      | tutorial                           | wynik          |
      | PPO krok po kroku                  | true           |
      | DQN z części                       | true           |
      | Rozhuśtaj wahadło z SAC            | true           |
      | Własna gra                         | 8              |
      | Własna transformacja i nagroda     | 2.0            |
      | Własna funkcja straty              | true           |
      | Gra widziana z obrazu              | [1, 1, 40, 20] |
      | Agent z pamięcią                   | [64, 5, 16]    |
      | Zbieranie danych w wielu procesach | 0.0            |
      | Śledzenie i wznawianie uczenia     | 8192           |
