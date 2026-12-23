Feature: Basic tutorials
  The reader copies code from the site, runs it and gets the same results.

  Scenario Outline: <tutorial>
    Given I open the tutorial site in English
    When I choose the tutorial "<tutorial>" from the list
    And I add the code of each step to a file and run it, getting the output shown on the page every time
    And I add the solution of the exercise
    Then the program finally prints "<result>"

    Examples:
      | tutorial                                    | result                   |
      | Your first game                             | 9                        |
      | Tensors in a nutshell                       | 1 0 1 [ CPULongType{3} ] |
      | How a network learns                        | true                     |
      | TensorDict: a dictionary of tensors         | 6.0                      |
      | Operations on a whole dictionary            | :float64                 |
      | What the game allows                        | 10.0                     |
      | Recording a game                            | true                     |
      | Many games at once                          | 12800 [64, 200, 1]       |
      | A step counter and a sum of rewards         | 4.0                      |
      | Data that suits a network                   | 1.0                      |
      | A network that reads a dictionary           | [10, 1]                  |
      | A policy without learning                   | true                     |
      | A policy that draws at random               | 2 0.2                    |
      | Continuous actions                          | 5.0                      |
      | Action values                               | [1000, 20, 2]            |
      | A memory of experience                      | 30 2                     |
      | The data collector                          | 9                        |
      | Which move was good                         | 100                      |
      | Your first trained policy                   | true                     |
      | A ready-made trainer and saving the network | true                     |
