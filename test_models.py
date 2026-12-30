"""Unit tests for numerical correctness, parity, and holdout safety."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"

import unittest
import numpy as np
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from models import (Standardizer,KNNClassifier,LinearRegressor,LogisticClassifier,
                    linear_loss_grad,logistic_loss_grad,sigmoid,gradient_descent)
from benchmark import (temporal_indices, decision_metrics, select_cost_threshold,
                       knn_oof_scores, bankruptcy_decision_study)


class TestNumerics(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(7)
        self.X=self.rng.normal(size=(100,4))
        self.theta=self.rng.normal(size=5)

    def finite_difference(self,objective):
        eps=1e-5
        eye=np.eye(len(self.theta))
        return np.array([(objective(self.theta+eps*v)[0]-objective(self.theta-eps*v)[0])/(2*eps)
                         for v in eye])

    def test_linear_gradient_matches_finite_difference(self):
        y=self.rng.normal(size=len(self.X))
        objective=lambda t:linear_loss_grad(t,self.X,y,.07)
        np.testing.assert_allclose(objective(self.theta)[1],self.finite_difference(objective),rtol=1e-6,atol=1e-7)

    def test_logistic_gradient_matches_finite_difference(self):
        y=self.rng.binomial(1,.3,size=len(self.X))
        objective=lambda t:logistic_loss_grad(t,self.X,y,.07)
        np.testing.assert_allclose(objective(self.theta)[1],self.finite_difference(objective),rtol=1e-6,atol=1e-7)

    def test_sigmoid_extremes_are_finite(self):
        p=sigmoid(np.array([-1e5,0,1e5]))
        np.testing.assert_allclose(p,[0,.5,1])

    def test_logistic_loss_stable_at_extreme_logits(self):
        X=np.array([[1000.],[-1000.]])
        loss,grad=logistic_loss_grad(np.array([0.,1000.]),X,np.array([0.,1.]),.1)
        self.assertTrue(np.isfinite(loss) and np.isfinite(grad).all())

    def test_optimizer_decreases_quadratic(self):
        theta,history,info=gradient_descent(lambda x:(float(.5*np.dot(x,x)),x),[4.,-8.])
        self.assertTrue(info["converged"])
        self.assertLess(np.linalg.norm(theta),1e-6)
        self.assertTrue(np.all(np.diff(history)<=0))


class TestPreprocessingAndKNN(unittest.TestCase):
    def test_train_only_standardizer_and_missing_values(self):
        train=np.array([[1,100],[3,np.nan],[5,300.]])
        scaler=Standardizer().fit(train)
        before=scaler.mean_.copy()
        out=scaler.transform([[1e6,np.nan]])
        np.testing.assert_allclose(scaler.mean_,before)
        np.testing.assert_allclose(scaler.median_,[3,200])
        self.assertTrue(np.isfinite(out).all())
        self.assertGreater(out[0,0],100)

    def test_all_missing_and_constant(self):
        s=Standardizer().fit([[np.nan,2],[np.nan,2]])
        np.testing.assert_allclose(s.transform([[np.nan,2]]),[[0,0]])

    def test_standardizer_unfit_and_wrong_shape(self):
        with self.assertRaises(RuntimeError): Standardizer().transform([[1]])
        s=Standardizer().fit([[1,2],[2,3]])
        with self.assertRaises(ValueError): s.transform([[1]])

    def test_knn_matches_sklearn(self):
        rng=np.random.default_rng(10)
        X=rng.normal(size=(40,3))
        y=rng.integers(0,3,size=40)
        t=rng.normal(size=(15,3))
        a=KNNClassifier(5).fit(X,y)
        b=KNeighborsClassifier(n_neighbors=5).fit(X,y)
        np.testing.assert_array_equal(a.predict(t),b.predict(t))
        np.testing.assert_allclose(a.predict_proba(t),b.predict_proba(t))

    def test_knn_ties_are_deterministic(self):
        m=KNNClassifier(2).fit([[-1],[1]],["z","a"])
        np.testing.assert_array_equal(m.predict([[0]]),["a"])
        np.testing.assert_allclose(m.predict_proba([[0]]),[[.5,.5]])

    def test_invalid_k_and_feature_count(self):
        with self.assertRaises(ValueError): KNNClassifier(0)
        with self.assertRaises(ValueError): KNNClassifier(3).fit([[1],[2]],[0,1])
        m=KNNClassifier(1).fit([[1],[2]],[0,1])
        with self.assertRaises(ValueError): m.predict([[1,2]])


class TestRegression(unittest.TestCase):
    def test_linear_recovers_exact_multivariate_coefficients(self):
        rng=np.random.default_rng(2)
        X=rng.normal(size=(180,3)); y=3+X@np.array([2.,-1.5,.4])
        m=LinearRegressor(l2=0,tol=1e-9).fit(X,y)
        np.testing.assert_allclose(m.coef_,[2,-1.5,.4],atol=1e-7)
        self.assertAlmostEqual(m.intercept_,3,places=7)

    def test_ridge_matches_reference_objective(self):
        rng=np.random.default_rng(21);X=rng.normal(size=(90,5));y=rng.normal(size=90)
        l2=.08
        m=LinearRegressor(l2,tol=1e-9).fit(X,y)
        ref=Ridge(alpha=l2*len(X)).fit(X,y)
        np.testing.assert_allclose(m.predict(X),ref.predict(X),atol=1e-6)
        self.assertTrue(np.all(np.diff(m.loss_history_)<=0))

    def test_logistic_matches_reference_probability(self):
        rng=np.random.default_rng(6);X=rng.normal(size=(200,4))
        y=rng.binomial(1,sigmoid(X@np.array([.5,-1,1.5,.25])))
        l2=.03
        m=LogisticClassifier(l2,tol=1e-9).fit(X,y)
        ref=LogisticRegression(C=1/(l2*len(X)),max_iter=1000,tol=1e-11).fit(X,y)
        np.testing.assert_allclose(m.predict_proba(X),ref.predict_proba(X),atol=1e-6)
        self.assertTrue(np.all(np.diff(m.loss_history_)<=0))

    def test_binary_classifier_rejects_single_class(self):
        with self.assertRaises(ValueError): LogisticClassifier().fit([[1],[2]],[1,1])

    def test_no_intercept_penalty(self):
        m=LinearRegressor(l2=1e3).fit([[0],[0],[0]], [3,3,3])
        self.assertAlmostEqual(m.intercept_,3)
        self.assertAlmostEqual(m.coef_[0],0)

    def test_probability_sum_and_threshold(self):
        m=LogisticClassifier().fit([[-2],[-1],[1],[2]],[0,0,1,1])
        X=np.array([[-2],[0],[2]])
        np.testing.assert_allclose(m.predict_proba(X).sum(axis=1),1)
        self.assertTrue(np.all(m.predict(X,.8)<=m.predict(X,.2)))


class TestChronology(unittest.TestCase):
    def test_month_groups_never_overlap(self):
        month=np.repeat(np.arange(12),5)
        tr,te,folds=temporal_indices(month)
        self.assertLess(month[tr].max(),month[te].min())
        self.assertEqual(len(np.unique(month[te])),3)
        for a,b in folds:
            self.assertLess(month[tr][a].max(),month[tr][b].min())


class TestBankruptcyDecision(unittest.TestCase):
    def test_confusion_and_cost(self):
        d=decision_metrics([0,0,1,1],[.1,.3,.2,.4],.25,20)
        self.assertEqual((d["tp"],d["fp"],d["fn"],d["tn"]),(1,1,1,1))
        self.assertEqual(d["cost"],21)
        self.assertEqual(d["recall"],.5)

    def test_cost_selection_and_ties(self):
        y=[0,0,1,1]; p=[.1,.3,.2,.4]
        self.assertEqual(select_cost_threshold(y,p,20)["threshold"],.2)
        self.assertEqual(select_cost_threshold(y,p,1)["threshold"],.4)

    def test_flag_none_possible_even_with_score_one(self):
        d=select_cost_threshold([0,0],[1.,1.],20)
        self.assertGreater(d["threshold"],1.)
        self.assertEqual(d["cost"],0)

    def test_oof_coverage_and_no_self_neighbors(self):
        X=np.array([[0.],[1.],[10.],[11.]])
        y=np.array([0,1,0,1])
        folds=[(np.array([2,3]),np.array([0,1])),
               (np.array([0,1]),np.array([2,3]))]
        np.testing.assert_allclose(knn_oof_scores(X,y,folds,1),[0,0,1,1])
        with self.assertRaises(ValueError):
            knn_oof_scores(X,y,folds[:1],1)

    def test_holdout_evaluation_does_not_reselect(self):
        ratios=(1,5,10,20,50)
        policies=[select_cost_threshold([0,1],[.1,.2],r) for r in ratios]
        study=bankruptcy_decision_study(policies,[0,1],[.9,.1])
        for row,chosen in zip(study["scenarios"],policies):
            self.assertEqual(row["holdout_selected"]["threshold"],chosen["threshold"])


if __name__=="__main__":
    unittest.main()
