Fixed
- **Adam MAP reports the loss at the point it returns.** On the single-start and the vmapped multistart Adam paths, `final_loss` was the loss before the last update while the returned parameters were a different iterate; it is now the loss at the returned point (the multistart winner is chosen by it). A diverging single-start run returns its best point, never one worse than its start.
