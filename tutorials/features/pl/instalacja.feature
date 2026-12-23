# language: pl
@install
Funkcja: Instalacja
  Kompiluje gem według instrukcji ze strony. Pozostałe scenariusze używają tak zainstalowanego gema.

  Scenariusz: Instalacja od zera
    Zakładając że otwieram stronę z tutorialami po polsku
    Kiedy przechodzę do strony "Instalacja"
    I wykonuję polecenia ze strony instalacji w pustym katalogu domowym
    Wtedy ostatnie polecenie wypisuje wynik ze strony
