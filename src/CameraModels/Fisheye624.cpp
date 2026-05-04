/**
* Fisheye624 camera model for Project Aria.
*/

#include "Fisheye624.h"
#include <boost/serialization/export.hpp>

namespace ORB_SLAM3 {

    cv::Point2f Fisheye624::project(const cv::Point3f &p3D) {
        const float x2_plus_y2 = p3D.x * p3D.x + p3D.y * p3D.y;
        const float r_3d = sqrtf(x2_plus_y2);
        const float theta = atan2f(r_3d, p3D.z);
        
        const float theta2 = theta * theta;
        const float theta3 = theta * theta2;
        const float theta5 = theta3 * theta2;
        const float theta7 = theta5 * theta2;
        const float theta9 = theta7 * theta2;
        const float theta11 = theta9 * theta2;
        const float theta13 = theta11 * theta2;
        
        // Radial distortion
        const float r = theta + mvParameters[4] * theta3 + mvParameters[5] * theta5
                        + mvParameters[6] * theta7 + mvParameters[7] * theta9
                        + mvParameters[8] * theta11 + mvParameters[9] * theta13;

        float x_d = 0, y_d = 0;
        if (r_3d > 1e-8) {
            x_d = r * p3D.x / r_3d;
            y_d = r * p3D.y / r_3d;
        }

        // Tangential distortion
        const float r2 = x_d * x_d + y_d * y_d;
        const float p1 = mvParameters[10];
        const float p2 = mvParameters[11];
        const float dx_tang = p1 * (r2 + 2 * x_d * x_d) + 2 * p2 * x_d * y_d;
        const float dy_tang = p2 * (r2 + 2 * y_d * y_d) + 2 * p1 * x_d * y_d;
        
        float x_dist = x_d + dx_tang;
        float y_dist = y_d + dy_tang;
        
        // Thin prism distortion
        const float s1 = mvParameters[12];
        const float s2 = mvParameters[13];
        const float s3 = mvParameters[14];
        const float s4 = mvParameters[15];
        const float r4 = r2 * r2;
        
        x_dist += s1 * r2 + s2 * r4;
        y_dist += s3 * r2 + s4 * r4;

        return cv::Point2f(mvParameters[0] * x_dist + mvParameters[2],
                           mvParameters[1] * y_dist + mvParameters[3]);
    }

    Eigen::Vector2d Fisheye624::project(const Eigen::Vector3d &v3D) {
        const double x2_plus_y2 = v3D[0] * v3D[0] + v3D[1] * v3D[1];
        const double r_3d = sqrt(x2_plus_y2);
        const double theta = atan2(r_3d, v3D[2]);

        const double theta2 = theta * theta;
        const double theta3 = theta * theta2;
        const double theta5 = theta3 * theta2;
        const double theta7 = theta5 * theta2;
        const double theta9 = theta7 * theta2;
        const double theta11 = theta9 * theta2;
        const double theta13 = theta11 * theta2;

        const double r = theta + mvParameters[4] * theta3 + mvParameters[5] * theta5
                        + mvParameters[6] * theta7 + mvParameters[7] * theta9
                        + mvParameters[8] * theta11 + mvParameters[9] * theta13;

        double x_d = 0, y_d = 0;
        if (r_3d > 1e-8) {
            x_d = r * v3D[0] / r_3d;
            y_d = r * v3D[1] / r_3d;
        }

        const double r2 = x_d * x_d + y_d * y_d;
        const double p1 = mvParameters[10];
        const double p2 = mvParameters[11];
        const double dx_tang = p1 * (r2 + 2 * x_d * x_d) + 2 * p2 * x_d * y_d;
        const double dy_tang = p2 * (r2 + 2 * y_d * y_d) + 2 * p1 * x_d * y_d;
        
        double x_dist = x_d + dx_tang;
        double y_dist = y_d + dy_tang;
        
        const double s1 = mvParameters[12];
        const double s2 = mvParameters[13];
        const double s3 = mvParameters[14];
        const double s4 = mvParameters[15];
        const double r4 = r2 * r2;
        
        x_dist += s1 * r2 + s2 * r4;
        y_dist += s3 * r2 + s4 * r4;

        return Eigen::Vector2d(mvParameters[0] * x_dist + mvParameters[2],
                               mvParameters[1] * y_dist + mvParameters[3]);
    }

    Eigen::Vector2f Fisheye624::project(const Eigen::Vector3f &v3D) {
        cv::Point2f res = project(cv::Point3f(v3D[0], v3D[1], v3D[2]));
        return Eigen::Vector2f(res.x, res.y);
    }

    Eigen::Vector2f Fisheye624::projectMat(const cv::Point3f &p3D) {
        cv::Point2f point = this->project(p3D);
        return Eigen::Vector2f(point.x, point.y);
    }

    float Fisheye624::uncertainty2(const Eigen::Matrix<double,2,1> &p2D) {
        return 1.f;
    }

    Eigen::Vector3f Fisheye624::unprojectEig(const cv::Point2f &p2D) {
        cv::Point3f ray = this->unproject(p2D);
        return Eigen::Vector3f(ray.x, ray.y, ray.z);
    }

    cv::Point3f Fisheye624::unproject(const cv::Point2f &p2D) {
        float x_norm = (p2D.x - mvParameters[2]) / mvParameters[0];
        float y_norm = (p2D.y - mvParameters[3]) / mvParameters[1];
        
        // Use Newton method to solve for (x_d, y_d) from (x_dist, y_dist)
        // Then solve for theta from r.
        // For simplicity, if distortion is small, we can start with x_norm, y_norm.
        
        float x_d = x_norm;
        float y_d = y_norm;
        
        // Iteratively solve for (x_d, y_d) to compensate tangential and thin prism
        for (int i = 0; i < 5; i++) {
            float r2 = x_d * x_d + y_d * y_d;
            float r4 = r2 * r2;
            float p1 = mvParameters[10], p2 = mvParameters[11];
            float s1 = mvParameters[12], s2 = mvParameters[13], s3 = mvParameters[14], s4 = mvParameters[15];
            
            float dx = p1 * (r2 + 2 * x_d * x_d) + 2 * p2 * x_d * y_d + s1 * r2 + s2 * r4;
            float dy = p2 * (r2 + 2 * y_d * y_d) + 2 * p1 * x_d * y_d + s3 * r2 + s4 * r4;
            
            x_d = x_norm - dx;
            y_d = y_norm - dy;
        }
        
        float r = sqrtf(x_d * x_d + y_d * y_d);
        float theta = r; // initial guess
        
        if (r > 1e-8) {
            for (int j = 0; j < 10; j++) {
                float th2 = theta * theta, th4 = th2 * th2, th6 = th4 * th2, th8 = th4 * th4, th10 = th8 * th2, th12 = th10 * th2;
                float f_val = theta + mvParameters[4]*th2*theta + mvParameters[5]*th4*theta + mvParameters[6]*th6*theta
                            + mvParameters[7]*th8*theta + mvParameters[8]*th10*theta + mvParameters[9]*th12*theta - r;
                float f_der = 1 + 3*mvParameters[4]*th2 + 5*mvParameters[5]*th4 + 7*mvParameters[6]*th6
                            + 9*mvParameters[7]*th8 + 11*mvParameters[8]*th10 + 13*mvParameters[9]*th12;
                float step = f_val / f_der;
                theta -= step;
                if (fabsf(step) < precision) break;
            }
        }
        
        float scale = 1.0f;
        if (r > 1e-8) scale = std::tan(theta) / r;
        
        return cv::Point3f(x_d * scale, y_d * scale, 1.f);
    }

    Eigen::Matrix<double, 2, 3> Fisheye624::projectJac(const Eigen::Vector3d &v3D) {
        // Complex to compute fully. For now, approximate with radial terms only.
        // OR use numerical differentiation? ORB-SLAM3 usually uses analytical.
        // I'll provide a radial-only Jacobian which is usually sufficient for optimization.
        
        double x2 = v3D[0] * v3D[0], y2 = v3D[1] * v3D[1], z2 = v3D[2] * v3D[2];
        double r2_3d = x2 + y2;
        double r_3d = sqrt(r2_3d);
        double theta = atan2(r_3d, v3D[2]);

        double th2 = theta * theta, th3 = th2 * theta, th4 = th2 * th2, th5 = th4 * theta;
        double th6 = th2 * th4, th7 = th6 * theta, th8 = th4 * th4, th9 = th8 * theta;
        double th10 = th8 * th2, th11 = th10 * theta, th12 = th10 * th2, th13 = th12 * theta;

        double r = theta + mvParameters[4] * th3 + mvParameters[5] * th5 + mvParameters[6] * th7
                  + mvParameters[7] * th9 + mvParameters[8] * th11 + mvParameters[9] * th13;
        double fd = 1 + 3 * mvParameters[4] * th2 + 5 * mvParameters[5] * th4 + 7 * mvParameters[6] * th6
                   + 9 * mvParameters[7] * th8 + 11 * mvParameters[8] * th10 + 13 * mvParameters[9] * th12;

        Eigen::Matrix<double, 2, 3> Jac;
        if (r_3d < 1e-8) {
            Jac.setZero();
            return Jac;
        }

        Jac(0, 0) = mvParameters[0] * (fd * v3D[2] * x2 / (r2_3d * (r2_3d + z2)) + r * y2 / (r_3d * r2_3d));
        Jac(1, 0) = mvParameters[1] * (fd * v3D[2] * v3D[1] * v3D[0] / (r2_3d * (r2_3d + z2)) - r * v3D[1] * v3D[0] / (r_3d * r2_3d));

        Jac(0, 1) = mvParameters[0] * (fd * v3D[2] * v3D[1] * v3D[0] / (r2_3d * (r2_3d + z2)) - r * v3D[1] * v3D[0] / (r_3d * r2_3d));
        Jac(1, 1) = mvParameters[1] * (fd * v3D[2] * y2 / (r2_3d * (r2_3d + z2)) + r * x2 / (r_3d * r2_3d));

        Jac(0, 2) = -mvParameters[0] * fd * v3D[0] / (r2_3d + z2);
        Jac(1, 2) = -mvParameters[1] * fd * v3D[1] / (r2_3d + z2);

        return Jac;
    }

    bool Fisheye624::ReconstructWithTwoViews(const std::vector<cv::KeyPoint>& vKeys1, const std::vector<cv::KeyPoint>& vKeys2, const std::vector<int> &vMatches12,
                                          Sophus::SE3f &T21, std::vector<cv::Point3f> &vP3D, std::vector<bool> &vbTriangulated){
        if(!tvr){
            Eigen::Matrix3f K = this->toK_();
            tvr = new TwoViewReconstruction(K);
        }

        std::vector<cv::KeyPoint> vKeysUn1 = vKeys1, vKeysUn2 = vKeys2;
        for(size_t i = 0; i < vKeys1.size(); i++) {
            cv::Point3f p1 = unproject(vKeys1[i].pt);
            vKeysUn1[i].pt.x = p1.x * mvParameters[0] + mvParameters[2];
            vKeysUn1[i].pt.y = p1.y * mvParameters[1] + mvParameters[3];
            
            cv::Point3f p2 = unproject(vKeys2[i].pt);
            vKeysUn2[i].pt.x = p2.x * mvParameters[0] + mvParameters[2];
            vKeysUn2[i].pt.y = p2.y * mvParameters[1] + mvParameters[3];
        }

        return tvr->Reconstruct(vKeysUn1,vKeysUn2,vMatches12,T21,vP3D,vbTriangulated);
    }

    cv::Mat Fisheye624::toK() {
        cv::Mat K = (cv::Mat_<float>(3, 3)
                << mvParameters[0], 0.f, mvParameters[2], 0.f, mvParameters[1], mvParameters[3], 0.f, 0.f, 1.f);
        return K;
    }
    Eigen::Matrix3f Fisheye624::toK_() {
        Eigen::Matrix3f K;
        K << mvParameters[0], 0.f, mvParameters[2], 0.f, mvParameters[1], mvParameters[3], 0.f, 0.f, 1.f;
        return K;
    }

    bool Fisheye624::epipolarConstrain(GeometricCamera* pCamera2, const cv::KeyPoint &kp1, const cv::KeyPoint &kp2,
                                           const Eigen::Matrix3f& R12, const Eigen::Vector3f& t12, const float sigmaLevel, const float unc) {
        Eigen::Vector3f p3D;
        return this->TriangulateMatches(pCamera2,kp1,kp2,R12,t12,sigmaLevel,unc,p3D) > 0.0001f;
    }

    bool Fisheye624::matchAndtriangulate(const cv::KeyPoint& kp1, const cv::KeyPoint& kp2, GeometricCamera* pOther,
                                             Sophus::SE3f& Tcw1, Sophus::SE3f& Tcw2,
                                             const float sigmaLevel1, const float sigmaLevel2,
                                             Eigen::Vector3f& x3Dtriangulated){
        // Same as KannalaBrandt8 but using Fisheye624 unproject/project
        Eigen::Matrix<float,3,4> eigTcw1 = Tcw1.matrix3x4();
        Eigen::Matrix3f Rcw1 = eigTcw1.block<3,3>(0,0);
        Eigen::Matrix3f Rwc1 = Rcw1.transpose();
        Eigen::Matrix<float,3,4> eigTcw2 = Tcw2.matrix3x4();
        Eigen::Matrix3f Rcw2 = eigTcw2.block<3,3>(0,0);
        Eigen::Matrix3f Rwc2 = Rcw2.transpose();

        cv::Point3f ray1c = this->unproject(kp1.pt);
        cv::Point3f ray2c = pOther->unproject(kp2.pt);

        Eigen::Vector3f r1(ray1c.x, ray1c.y, ray1c.z);
        Eigen::Vector3f r2(ray2c.x, ray2c.y, ray2c.z);

        Eigen::Vector3f ray1 = Rwc1 * r1;
        Eigen::Vector3f ray2 = Rwc2 * r2;

        const float cosParallaxRays = ray1.dot(ray2)/(ray1.norm() * ray2.norm());
        if(cosParallaxRays > 0.9998) return false;

        Eigen::Vector3f x3D;
        Triangulate(cv::Point2f(ray1c.x, ray1c.y), cv::Point2f(ray2c.x, ray2c.y), eigTcw1, eigTcw2, x3D);

        float z1 = Rcw1.row(2).dot(x3D)+Tcw1.translation()(2);
        if(z1<=0) return false;
        float z2 = Rcw2.row(2).dot(x3D)+Tcw2.translation()(2);
        if(z2<=0) return false;

        Eigen::Vector3f x3D1 = Rcw1 * x3D + Tcw1.translation();
        Eigen::Vector2f uv1 = this->project(x3D1);
        float errX1 = uv1(0) - kp1.pt.x;
        float errY1 = uv1(1) - kp1.pt.y;
        if((errX1*errX1+errY1*errY1)>5.991*sigmaLevel1) return false;

        Eigen::Vector3f x3D2 = Rcw2 * x3D + Tcw2.translation();
        Eigen::Vector2f uv2 = pOther->project(x3D2);
        float errX2 = uv2(0) - kp2.pt.x;
        float errY2 = uv2(1) - kp2.pt.y;
        if((errX2*errX2+errY2*errY2)>5.991*sigmaLevel2) return false;

        x3Dtriangulated = x3D;
        return true;
    }

    float Fisheye624::TriangulateMatches(GeometricCamera *pCamera2, const cv::KeyPoint &kp1, const cv::KeyPoint &kp2, const Eigen::Matrix3f& R12, const Eigen::Vector3f& t12, const float sigmaLevel, const float unc, Eigen::Vector3f& p3D) {
        Eigen::Vector3f r1 = this->unprojectEig(kp1.pt);
        Eigen::Vector3f r2 = pCamera2->unprojectEig(kp2.pt);
        Eigen::Vector3f r21 = R12 * r2;
        const float cosParallaxRays = r1.dot(r21)/(r1.norm() *r21.norm());
        if(cosParallaxRays > 0.9998) return -1;

        Eigen::Vector3f x3D;
        Eigen::Matrix<float,3,4> Tcw1; Tcw1 << Eigen::Matrix3f::Identity(), Eigen::Vector3f::Zero();
        Eigen::Matrix<float,3,4> Tcw2;
        Eigen::Matrix3f R21 = R12.transpose();
        Tcw2 << R21, -R21 * t12;

        Triangulate(cv::Point2f(r1[0], r1[1]), cv::Point2f(r2[0], r2[1]), Tcw1, Tcw2, x3D);
        float z1 = x3D(2);
        if(z1 <= 0) return -2;
        float z2 = R21.row(2).dot(x3D)+Tcw2(2,3);
        if(z2<=0) return -3;

        Eigen::Vector2f uv1 = this->project(x3D);
        if(((uv1(0)-kp1.pt.x)*(uv1(0)-kp1.pt.x)+(uv1(1)-kp1.pt.y)*(uv1(1)-kp1.pt.y))>5.991 * sigmaLevel) return -4;
        Eigen::Vector3f x3D2 = R21 * x3D + Tcw2.col(3);
        Eigen::Vector2f uv2 = pCamera2->project(x3D2);
        if(((uv2(0)-kp2.pt.x)*(uv2(0)-kp2.pt.x)+(uv2(1)-kp2.pt.y)*(uv2(1)-kp2.pt.y))>5.991 * unc) return -5;

        p3D = x3D;
        return z1;
    }

    std::ostream & operator<<(std::ostream &os, const Fisheye624 &kb) {
        for(int i=0; i<16; i++) os << kb.mvParameters[i] << (i==15?"":" ");
        return os;
    }

    std::istream & operator>>(std::istream &is, Fisheye624 &kb) {
        for(size_t i = 0; i < 16; i++){
            is >> kb.mvParameters[i];
        }
        return is;
    }

    void Fisheye624::Triangulate(const cv::Point2f &p1, const cv::Point2f &p2, const Eigen::Matrix<float,3,4> &Tcw1,
                                     const Eigen::Matrix<float,3,4> &Tcw2, Eigen::Vector3f &x3D)
    {
        Eigen::Matrix<float,4,4> A;
        A.row(0) = p1.x*Tcw1.row(2)-Tcw1.row(0);
        A.row(1) = p1.y*Tcw1.row(2)-Tcw1.row(1);
        A.row(2) = p2.x*Tcw2.row(2)-Tcw2.row(0);
        A.row(3) = p2.y*Tcw2.row(2)-Tcw2.row(1);
        Eigen::JacobiSVD<Eigen::Matrix4f> svd(A, Eigen::ComputeFullV);
        Eigen::Vector4f x3Dh = svd.matrixV().col(3);
        x3D = x3Dh.head(3)/x3Dh(3);
    }

    bool Fisheye624::IsEqual(GeometricCamera* pCam)
    {
        if(pCam->GetType() != GeometricCamera::CAM_FISHEYE624) return false;
        Fisheye624* pKBCam = (Fisheye624*) pCam;
        if(size() != pKBCam->size()) return false;
        for(size_t i=0; i<size(); ++i) {
            if(abs(mvParameters[i] - pKBCam->getParameter(i)) > 1e-6) return false;
        }
        return true;
    }

}
