Feature: Intermediate tutorials
  The reader copies code from the site, runs it and gets the same results.

  Scenario Outline: <tutorial>
    Given I open the tutorial site in English
    When I choose the tutorial "<tutorial>" from the list
    And I add the code of each step to a file and run it, getting the output shown on the page every time
    And I add the solution of the exercise
    Then the program finally prints "<result>"

    Examples:
      | tutorial                          | result         |
      | PPO step by step                  | true           |
      | DQN from parts                    | true           |
      | Swing up a pendulum with SAC      | true           |
      | Your own game                     | 8              |
      | Your own transform and reward     | 2.0            |
      | Your own loss function            | true           |
      | A game seen as an image           | [1, 1, 40, 20] |
      | An agent with memory              | [64, 5, 16]    |
      | Collecting data in many processes | 0.0            |
      | Monitoring and resuming training  | 8192           |
