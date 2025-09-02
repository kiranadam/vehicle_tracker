import numpy as np

class EKF4:
    """
    EKF with constant velocity: state [x, y, vx, vy]^T
    """
    def __init__(self, dt=1.0, process_var=1.0, meas_var=10.0):
        self.dt = dt
        self.x = np.zeros((4,1), dtype=float)
        self.P = np.eye(4) * 20.0
        self.F = np.array([[1,0,dt,0],
                           [0,1,0,dt],
                           [0,0,1,0],
                           [0,0,0,1]], dtype=float)
        self.Q = np.eye(4) * process_var
        self.H = np.array([[1,0,0,0],
                           [0,1,0,0]], dtype=float)
        self.R = np.eye(2) * meas_var

    def initiate(self, x, y, vx=0.0, vy=0.0):
        self.x[:] = np.array([[x],[y],[vx],[vy]], dtype=float)
        self.P = np.eye(4) * 20.0

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update(self, zx, zy):
        z = np.array([[zx],[zy]], dtype=float)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        y = z - (self.H @ self.x)
        self.x = self.x + K @ y
        I = np.eye(self.P.shape[0])
        self.P = (I - K @ self.H) @ self.P

    def z_pred_and_S(self):
        z_hat = (self.H @ self.x).reshape(-1)
        S = self.H @ self.P @ self.H.T + self.R
        return z_hat, S

    def mahalanobis2(self, zx, zy):
        z_hat, S = self.z_pred_and_S()
        dz = np.array([zx - z_hat[0], zy - z_hat[1]], dtype=float)
        try:
            Sinv = np.linalg.inv(S)
        except Exception:
            Sinv = np.linalg.pinv(S)
        return float(dz.T @ Sinv @ dz)
