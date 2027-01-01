Fixed
- In single precision, a parameter more than about 5.4 sigma into the lower tail of its prior was rounded onto the lower bound. For `agn_ir_frac` that set the value to exactly 0, which switched the infrared tie off. The normal CDF now uses `erfc` below -4 sigma, so the tail keeps its value. Double precision draws above -4 sigma are unchanged (#4591).
